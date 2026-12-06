"""Backend Supabase PostgreSQL client management for IDeve.

Reads credentials strictly from environment variables (loaded from `.env` via
python-dotenv). Privileged service-role credentials remain exclusively on the
backend and are never hardcoded or exposed to client browsers.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from supabase import Client, create_client

from ideve.config import DEFAULT_CONFIG, SupabaseConfig

_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENT: Client | None = None
_CACHED_SIGNATURE: tuple[str, str] | None = None

_PLACEHOLDER_MARKERS = (
    "your-project-ref",
    "your-service-role-key",
    "example.supabase.co",
    "<your",
)


class SupabaseConfigError(RuntimeError):
    """Raised when required Supabase environment variables are missing or invalid."""


class SupabaseDatabaseError(RuntimeError):
    """Raised when a Supabase PostgreSQL query or mutation fails."""


def load_env(env_path: Path | str | None = None, override: bool = False) -> None:
    """Load backend environment variables from `.env` if present."""
    target = Path(env_path) if env_path is not None else DEFAULT_CONFIG.supabase.env_path
    if target.exists():
        load_dotenv(dotenv_path=target, override=override)


def _is_placeholder(value: str) -> bool:
    low = value.strip().lower()
    return any(marker in low for marker in _PLACEHOLDER_MARKERS)


def get_supabase_credentials(
    env_path: Path | str | None = None,
) -> tuple[str, str]:
    """Return `(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)` from backend environment.

    Raises:
        SupabaseConfigError: If either variable is unset, empty, malformed, or a placeholder.
    """
    load_env(env_path=env_path)

    url = (os.getenv("SUPABASE_URL") or "").strip()
    service_key = (os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()

    missing: list[str] = []
    if not url or _is_placeholder(url):
        missing.append("SUPABASE_URL")
    if not service_key or _is_placeholder(service_key):
        missing.append("SUPABASE_SERVICE_ROLE_KEY")

    if missing:
        raise SupabaseConfigError(
            "Missing required Supabase backend environment variable(s): "
            + ", ".join(missing)
            + ". Populate `.env` with your project URL and backend Service Role key."
        )

    if not (url.startswith("https://") or url.startswith("http://")):
        raise SupabaseConfigError(
            "SUPABASE_URL must be a valid HTTP(S) URL (e.g., https://<project-ref>.supabase.co)."
        )

    return url, service_key


def is_supabase_configured(env_path: Path | str | None = None) -> tuple[bool, str]:
    """Check whether required backend Supabase credentials are present in `.env` / environment."""
    try:
        url, _ = get_supabase_credentials(env_path=env_path)
        return True, f"Configured for {url}"
    except SupabaseConfigError as exc:
        return False, str(exc)


def is_verification_logging_enabled(env_path: Path | str | None = None) -> bool:
    """Return whether verification audit logs should be written to `verification_logs`."""
    load_env(env_path=env_path)
    raw = (os.getenv("IDEVE_ENABLE_VERIFICATION_LOGS") or "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def get_supabase_client(
    force_refresh: bool = False,
    env_path: Path | str | None = None,
) -> Client:
    """Return a cached official Supabase Python Client authenticated with the backend key."""
    global _CACHED_CLIENT, _CACHED_SIGNATURE

    url, service_key = get_supabase_credentials(env_path=env_path)
    signature = (url, service_key)

    with _CLIENT_LOCK:
        if not force_refresh and _CACHED_CLIENT is not None and _CACHED_SIGNATURE == signature:
            return _CACHED_CLIENT

        try:
            client = create_client(url, service_key)
        except Exception as exc:
            raise SupabaseDatabaseError(
                f"Unable to initialize Supabase client: {type(exc).__name__}: {exc}"
            ) from exc

        _CACHED_CLIENT = client
        _CACHED_SIGNATURE = signature
        return client


def reset_cached_client() -> None:
    """Clear the cached Supabase client (useful after updating environment variables)."""
    global _CACHED_CLIENT, _CACHED_SIGNATURE
    with _CLIENT_LOCK:
        _CACHED_CLIENT = None
        _CACHED_SIGNATURE = None


def check_supabase_connection(
    config: SupabaseConfig | None = None,
    client: Client | None = None,
) -> tuple[bool, str]:
    """Verify real live connectivity and presence of all three IDeve PostgreSQL tables.

    Never mocks or fakes success — returns `(False, exact_reason)` if credentials are
    missing, network is unreachable, authentication fails, or schema tables are absent.
    """
    cfg = config or DEFAULT_CONFIG.supabase
    try:
        sb = client or get_supabase_client(env_path=cfg.env_path)
    except (SupabaseConfigError, SupabaseDatabaseError) as exc:
        return False, str(exc)

    required_tables = (
        cfg.students_table,
        cfg.issued_ids_table,
        cfg.verification_logs_table,
    )
    missing_or_error: list[str] = []
    for table_name in required_tables:
        try:
            sb.table(table_name).select("*", count="exact").limit(0).execute()
        except Exception as exc:
            missing_or_error.append(f"{table_name}: {type(exc).__name__}: {exc}")

    if missing_or_error:
        return (
            False,
            "Supabase reachable check failed. Ensure `supabase/schema.sql` has been applied "
            "and credentials are valid. Details: " + " | ".join(missing_or_error),
        )

    return True, "Connected to Supabase PostgreSQL (students, issued_ids, verification_logs ready)."
