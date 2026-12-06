"""Supabase PostgreSQL institutional registry and audit logging for IDeve.

Replaces local SQLite with three PostgreSQL tables managed through the official
Python Supabase client:
  - `students`: canonical student/staff records (student_id TEXT PK preserves leading zeros)
  - `issued_ids`: issued ID cards linked to students with validity dates and status
  - `verification_logs`: privacy-preserving audit log of screening results
"""

from __future__ import annotations

import csv
import hashlib
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from supabase import Client

from ideve.config import DEFAULT_CONFIG, DecisionConfig, SupabaseConfig
from ideve.field_parser import normalize_date, normalize_id, normalize_name, normalize_text
from ideve.schemas import (
    AnalysisResult,
    ExtractedFields,
    FieldComparison,
    RegistryMatchStatus,
    RegistryRecord,
    RegistryResult,
    VerificationLogEntry,
)
from ideve.supabase_client import (
    SupabaseConfigError,
    SupabaseDatabaseError,
    get_supabase_client,
    is_verification_logging_enabled,
)

_SELECT_STUDENT_WITH_IDS = (
    "student_id, full_name, department, institution, record_type, "
    "issued_ids(id, card_number, valid_until, status, revocation_reason, issued_at, updated_at)"
)


def _pick_primary_issued_id(
    issued_rows: list[dict[str, Any]],
    preferred_card_number: str | None = None,
) -> dict[str, Any] | None:
    """Choose the relevant issued_ids row for a student (exact card match, else latest)."""
    if not issued_rows:
        return None
    if preferred_card_number:
        pref = preferred_card_number.upper()
        for row in issued_rows:
            if str(row.get("card_number") or "").upper() == pref:
                return row
    # Otherwise prefer most recently updated / issued card
    sorted_rows = sorted(
        issued_rows,
        key=lambda r: (str(r.get("updated_at") or ""), str(r.get("issued_at") or "")),
        reverse=True,
    )
    return sorted_rows[0]


def _row_to_registry_record(
    student_row: dict[str, Any],
    preferred_card_number: str | None = None,
) -> RegistryRecord:
    """Combine a Supabase `students` row and its nested `issued_ids` into a RegistryRecord."""
    issued_list = student_row.get("issued_ids") or []
    if isinstance(issued_list, dict):
        issued_list = [issued_list]

    issued = _pick_primary_issued_id(issued_list, preferred_card_number=preferred_card_number)
    return RegistryRecord(
        student_id=str(student_row["student_id"]),
        full_name=str(student_row["full_name"]),
        department=str(student_row.get("department") or ""),
        institution=str(student_row.get("institution") or ""),
        valid_until=str(issued["valid_until"]) if issued and issued.get("valid_until") else None,
        status=str(issued.get("status") or "inactive").lower() if issued else "inactive",
        record_type=str(student_row.get("record_type") or "student").lower(),
        card_number=str(issued["card_number"]) if issued and issued.get("card_number") else None,
        issued_id_uuid=str(issued["id"]) if issued and issued.get("id") else None,
        revocation_reason=(
            str(issued["revocation_reason"])
            if issued and issued.get("revocation_reason")
            else None
        ),
    )


def _resolve_client(client: Client | None = None) -> Client:
    return client if client is not None else get_supabase_client()


# ---------------------------------------------------------------------------
# CRUD Operations on Supabase (`students`, `issued_ids`, `verification_logs`)
# ---------------------------------------------------------------------------


def list_registry_records(
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> list[RegistryRecord]:
    """Retrieve all registered students/staff along with their issued ID status from Supabase."""
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    sb = _resolve_client(client)
    try:
        resp = (
            sb.table(cfg.students_table)
            .select(_SELECT_STUDENT_WITH_IDS)
            .order("record_type")
            .order("student_id")
            .execute()
        )
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to list student records from Supabase: {type(exc).__name__}: {exc}"
        ) from exc

    return [_row_to_registry_record(row) for row in (resp.data or [])]


def get_student_record(
    student_id: str,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> RegistryRecord | None:
    """Retrieve a single student/staff record by normalized student_id or card_number."""
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    clean_id = normalize_id(student_id)
    if not clean_id:
        return None

    sb = _resolve_client(client)
    try:
        # 1. Primary lookup by students.student_id (case-insensitive exact match preserving leading zeros)
        resp = (
            sb.table(cfg.students_table)
            .select(_SELECT_STUDENT_WITH_IDS)
            .ilike("student_id", clean_id)
            .limit(1)
            .execute()
        )
        rows = resp.data or []
        if rows:
            return _row_to_registry_record(rows[0], preferred_card_number=clean_id)

        # 2. Secondary lookup by issued_ids.card_number if card serial differs from student_id
        card_resp = (
            sb.table(cfg.issued_ids_table)
            .select(
                "id, student_id, card_number, valid_until, status, revocation_reason, "
                "students(student_id, full_name, department, institution, record_type)"
            )
            .ilike("card_number", clean_id)
            .limit(1)
            .execute()
        )
        card_rows = card_resp.data or []
        if card_rows:
            card_row = card_rows[0]
            student_nested = card_row.get("students")
            if isinstance(student_nested, dict):
                merged = dict(student_nested)
                merged["issued_ids"] = [card_row]
                return _row_to_registry_record(merged, preferred_card_number=clean_id)
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to query Supabase for student record: {type(exc).__name__}: {exc}"
        ) from exc

    return None


def insert_student_record(
    record: RegistryRecord,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> RegistryRecord:
    """Insert a new student and their issued ID record into Supabase."""
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    clean_id = normalize_id(record.student_id)
    if not clean_id:
        raise ValueError("student_id cannot be empty.")

    sb = _resolve_client(client)
    card_num = normalize_id(record.card_number) if record.card_number else clean_id
    student_payload = {
        "student_id": clean_id,
        "full_name": record.full_name.strip(),
        "department": record.department.strip(),
        "institution": record.institution.strip(),
        "record_type": record.record_type.strip().lower(),
    }
    issued_payload = {
        "student_id": clean_id,
        "card_number": card_num,
        "valid_until": record.valid_until.strip() if record.valid_until else None,
        "status": record.status.strip().lower(),
        "revocation_reason": record.revocation_reason,
    }
    try:
        sb.table(cfg.students_table).insert(student_payload).execute()
        issued_resp = sb.table(cfg.issued_ids_table).insert(issued_payload).execute()
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to insert student record into Supabase: {type(exc).__name__}: {exc}"
        ) from exc

    issued_row = (issued_resp.data or [{}])[0]
    return RegistryRecord(
        student_id=clean_id,
        full_name=student_payload["full_name"],
        department=student_payload["department"],
        institution=student_payload["institution"],
        valid_until=issued_payload["valid_until"],
        status=issued_payload["status"],
        record_type=student_payload["record_type"],
        card_number=card_num,
        issued_id_uuid=str(issued_row["id"]) if issued_row.get("id") else None,
        revocation_reason=issued_payload["revocation_reason"],
    )


def upsert_registry_record(
    record: RegistryRecord,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> RegistryRecord:
    """Insert or update a student record and its associated issued_ids row in Supabase."""
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    clean_id = normalize_id(record.student_id)
    if not clean_id:
        raise ValueError("student_id cannot be empty.")

    sb = _resolve_client(client)
    card_num = normalize_id(record.card_number) if record.card_number else clean_id
    student_payload = {
        "student_id": clean_id,
        "full_name": record.full_name.strip(),
        "department": record.department.strip(),
        "institution": record.institution.strip(),
        "record_type": record.record_type.strip().lower(),
    }
    issued_payload = {
        "student_id": clean_id,
        "card_number": card_num,
        "valid_until": record.valid_until.strip() if record.valid_until else None,
        "status": record.status.strip().lower(),
        "revocation_reason": record.revocation_reason,
    }

    try:
        sb.table(cfg.students_table).upsert(student_payload, on_conflict="student_id").execute()
        issued_resp = (
            sb.table(cfg.issued_ids_table)
            .upsert(issued_payload, on_conflict="card_number")
            .execute()
        )
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to upsert student record in Supabase: {type(exc).__name__}: {exc}"
        ) from exc

    issued_row = (issued_resp.data or [{}])[0]
    return RegistryRecord(
        student_id=clean_id,
        full_name=student_payload["full_name"],
        department=student_payload["department"],
        institution=student_payload["institution"],
        valid_until=issued_payload["valid_until"],
        status=issued_payload["status"],
        record_type=student_payload["record_type"],
        card_number=card_num,
        issued_id_uuid=str(issued_row["id"]) if issued_row.get("id") else None,
        revocation_reason=issued_payload["revocation_reason"],
    )


def update_student_record(
    student_id: str,
    *,
    full_name: str | None = None,
    department: str | None = None,
    institution: str | None = None,
    record_type: str | None = None,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> bool:
    """Update mutable metadata fields on an existing `students` row in Supabase."""
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    clean_id = normalize_id(student_id)
    if not clean_id:
        return False

    updates: dict[str, Any] = {}
    if full_name is not None:
        updates["full_name"] = full_name.strip()
    if department is not None:
        updates["department"] = department.strip()
    if institution is not None:
        updates["institution"] = institution.strip()
    if record_type is not None:
        updates["record_type"] = record_type.strip().lower()
    if not updates:
        return False

    sb = _resolve_client(client)
    try:
        resp = (
            sb.table(cfg.students_table)
            .update(updates)
            .ilike("student_id", clean_id)
            .execute()
        )
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to update student record in Supabase: {type(exc).__name__}: {exc}"
        ) from exc

    return bool(resp.data)


def update_issued_id_status(
    student_id: str,
    status: str,
    valid_until: str | None = None,
    revocation_reason: str | None = None,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> bool:
    """Update the status/validity of an issued ID card in Supabase `issued_ids`."""
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    clean_id = normalize_id(student_id)
    if not clean_id:
        return False

    payload: dict[str, Any] = {"status": status.strip().lower()}
    if valid_until is not None:
        payload["valid_until"] = valid_until.strip() or None
    if revocation_reason is not None:
        payload["revocation_reason"] = revocation_reason

    sb = _resolve_client(client)
    try:
        resp = (
            sb.table(cfg.issued_ids_table)
            .update(payload)
            .ilike("student_id", clean_id)
            .execute()
        )
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to update issued ID status in Supabase: {type(exc).__name__}: {exc}"
        ) from exc

    return bool(resp.data)


def delete_registry_record(
    student_id: str,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> bool:
    """Delete a student record from Supabase (`issued_ids` cascades automatically)."""
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    clean_id = normalize_id(student_id)
    if not clean_id:
        return False

    sb = _resolve_client(client)
    try:
        resp = (
            sb.table(cfg.students_table)
            .delete()
            .ilike("student_id", clean_id)
            .execute()
        )
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to delete student record from Supabase: {type(exc).__name__}: {exc}"
        ) from exc

    return bool(resp.data)


def seed_registry_from_csv(
    csv_path: Path | str | None = None,
    force_reset: bool = False,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> int:
    """Seed Supabase `students` and `issued_ids` from `data/demo_registry.csv`.

    Returns the number of synthetic records upserted.
    """
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    source_csv = Path(csv_path) if csv_path is not None else DEFAULT_CONFIG.default_csv_path
    if not source_csv.exists():
        raise FileNotFoundError(f"Seed CSV file not found: {source_csv}")

    sb = _resolve_client(client)

    with source_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        student_rows: list[dict[str, Any]] = []
        issued_rows: list[dict[str, Any]] = []
        for row in reader:
            raw_id = row.get("student_id")
            if not raw_id:
                continue
            clean_id = normalize_id(raw_id) or raw_id.strip()
            status = row.get("status", "active").strip().lower()
            student_rows.append(
                {
                    "student_id": clean_id,
                    "full_name": row["full_name"].strip(),
                    "department": row.get("department", "").strip(),
                    "institution": row.get("institution", "").strip(),
                    "record_type": row.get("record_type", "student").strip().lower(),
                }
            )
            issued_rows.append(
                {
                    "student_id": clean_id,
                    "card_number": clean_id,
                    "valid_until": (row.get("valid_until") or "").strip() or None,
                    "status": status,
                    "revocation_reason": (
                        "Synthetic demo revoked record" if status == "revoked" else None
                    ),
                }
            )

    try:
        if force_reset:
            # Remove existing rows before re-seeding (PostgREST requires a filter on DELETE)
            sb.table(cfg.students_table).delete().neq("student_id", "").execute()

        if student_rows:
            sb.table(cfg.students_table).upsert(student_rows, on_conflict="student_id").execute()
            sb.table(cfg.issued_ids_table).upsert(issued_rows, on_conflict="card_number").execute()
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to seed Supabase demo registry: {type(exc).__name__}: {exc}"
        ) from exc

    return len(student_rows)


# ---------------------------------------------------------------------------
# Privacy-Preserving Verification Audit Logs (`verification_logs`)
# ---------------------------------------------------------------------------


def _hash_id_for_audit(raw_id: str | None) -> str | None:
    """Return a SHA-256 hex digest of the queried ID so raw IDs are not logged."""
    if not raw_id:
        return None
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()


def log_verification_result(
    result: AnalysisResult,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> str | None:
    """Persist a privacy-safe screening summary to Supabase `verification_logs`.

    Never stores uploaded image bytes, cardholder names, or raw OCR dumps.
    Returns the created log UUID, or None if logging is disabled or Supabase is unavailable.
    """
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    if not is_verification_logging_enabled(env_path=cfg.env_path):
        return None

    try:
        sb = _resolve_client(client)
    except (SupabaseConfigError, SupabaseDatabaseError):
        return None

    queried_norm = (
        result.fields.student_id.normalized_value
        if not result.fields.student_id.is_unknown
        else None
    )
    matched_record = result.registry.record
    checks_summary = [
        {
            "name": c.name,
            "category": c.category,
            "status": c.status.value,
            "metric": c.metric_value,
        }
        for c in result.checks
    ]

    payload = {
        "queried_id_hash": _hash_id_for_audit(queried_norm),
        "matched_student_id": matched_record.student_id if matched_record else None,
        "issued_id": matched_record.issued_id_uuid if matched_record else None,
        "classification": result.status.value,
        "registry_match_status": result.registry.match_status.value,
        "rule_ids": list(result.rule_ids),
        "checks_summary": checks_summary,
        "processing_ms": round(float(result.total_elapsed_ms), 2),
        "manual_review_required": result.status.value != "GENUINE",
        "manual_reviewed": False,
    }

    try:
        resp = sb.table(cfg.verification_logs_table).insert(payload).execute()
        rows = resp.data or []
        return str(rows[0]["id"]) if rows and rows[0].get("id") else None
    except Exception:
        # Logging failure must never crash or override the screening decision
        return None


def list_verification_logs(
    limit: int = 25,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> list[VerificationLogEntry]:
    """Retrieve recent verification audit log entries from Supabase."""
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    sb = _resolve_client(client)
    try:
        resp = (
            sb.table(cfg.verification_logs_table)
            .select(
                "id, verified_at, classification, registry_match_status, matched_student_id, "
                "rule_ids, processing_ms, manual_review_required, manual_reviewed, reviewer_note"
            )
            .order("verified_at", desc=True)
            .limit(limit)
            .execute()
        )
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to retrieve verification logs from Supabase: {type(exc).__name__}: {exc}"
        ) from exc

    entries: list[VerificationLogEntry] = []
    for row in resp.data or []:
        entries.append(
            VerificationLogEntry(
                id=str(row["id"]),
                verified_at=str(row.get("verified_at") or ""),
                classification=str(row.get("classification") or ""),
                registry_match_status=str(row.get("registry_match_status") or ""),
                matched_student_id=(
                    str(row["matched_student_id"]) if row.get("matched_student_id") else None
                ),
                rule_ids=list(row.get("rule_ids") or []),
                processing_ms=(
                    float(row["processing_ms"]) if row.get("processing_ms") is not None else None
                ),
                manual_review_required=bool(row.get("manual_review_required", True)),
                manual_reviewed=bool(row.get("manual_reviewed", False)),
                reviewer_note=str(row["reviewer_note"]) if row.get("reviewer_note") else None,
            )
        )
    return entries


def mark_verification_log_reviewed(
    log_id: str,
    reviewed: bool = True,
    reviewer_note: str | None = None,
    client: Client | None = None,
    supabase_config: SupabaseConfig | None = None,
) -> bool:
    """Record operator manual review acknowledgement on a Supabase `verification_logs` row."""
    cfg = supabase_config or DEFAULT_CONFIG.supabase
    if not log_id:
        return False

    sb = _resolve_client(client)
    payload: dict[str, Any] = {"manual_reviewed": bool(reviewed)}
    if reviewer_note is not None:
        payload["reviewer_note"] = reviewer_note

    try:
        resp = (
            sb.table(cfg.verification_logs_table)
            .update(payload)
            .eq("id", log_id)
            .execute()
        )
    except Exception as exc:
        raise SupabaseDatabaseError(
            f"Failed to update verification log review state: {type(exc).__name__}: {exc}"
        ) from exc

    return bool(resp.data)


# ---------------------------------------------------------------------------
# Pure Comparison Logic & End-to-End Verification Entry Point
# ---------------------------------------------------------------------------


def _similarity(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    return float(SequenceMatcher(None, a, b).ratio())


def _is_date_expired(valid_until: str | None, reference_date: date) -> bool:
    if not valid_until:
        return False
    norm = normalize_date(valid_until)
    if not norm:
        return False
    for fmt in ("%Y-%m-%d", "%Y-%m"):
        try:
            parsed = datetime.strptime(norm, fmt).date()
            if fmt == "%Y-%m":
                return (parsed.year, parsed.month) < (reference_date.year, reference_date.month)
            return parsed < reference_date
        except ValueError:
            continue
    return False


def evaluate_registry_record(
    fields: ExtractedFields,
    record: RegistryRecord,
    decision_config: DecisionConfig | None = None,
    reference_date: date | None = None,
) -> RegistryResult:
    """Compare extracted card fields against a canonical RegistryRecord."""
    cfg = decision_config or DEFAULT_CONFIG.decision
    ref_date = reference_date or date.today()
    comparisons: list[FieldComparison] = []

    # 1. ID comparison (matched)
    comparisons.append(
        FieldComparison(
            field_name="ID Number",
            extracted_value=fields.student_id.display_value,
            registry_value=record.student_id,
            status="MATCH",
            confidence=fields.student_id.confidence,
            similarity=1.0,
            note="Exact primary-key ID match in Supabase PostgreSQL (leading zeros preserved).",
        )
    )

    # 2. Full Name comparison
    reg_name_norm = normalize_name(record.full_name)
    ext_name_norm = fields.full_name.normalized_value
    name_sim = _similarity(ext_name_norm, reg_name_norm) if not fields.full_name.is_unknown else 0.0
    id_conf = fields.student_id.confidence if fields.student_id.confidence is not None else 1.0
    name_conf = fields.full_name.confidence if fields.full_name.confidence is not None else 0.0

    high_conf_name_conflict = False
    if fields.full_name.is_unknown or not ext_name_norm:
        name_status = "UNKNOWN"
        name_note = fields.full_name.reason or "Name unavailable or OCR confidence too low."
    elif ext_name_norm == reg_name_norm:
        name_status = "MATCH"
        name_note = "Cardholder name matches registered student/staff record."
    elif name_sim >= cfg.name_ocr_typo_threshold:
        name_status = "PARTIAL_MATCH"
        name_note = (
            f"Close spelling similarity ({name_sim:.0%}); possible OCR character error. "
            "Requires manual inspection."
        )
    else:
        name_status = "MISMATCH"
        if (
            id_conf >= cfg.authoritative_confidence_threshold
            and name_conf >= cfg.authoritative_confidence_threshold
            and name_sim < cfg.name_contradiction_ceiling
        ):
            high_conf_name_conflict = True
            name_note = (
                f"High-confidence contradiction: registered holder for ID {record.student_id} "
                f"does not match extracted name (similarity {name_sim:.0%})."
            )
        else:
            name_note = (
                f"Name differs from record (similarity {name_sim:.0%}), but OCR confidence "
                "is insufficient to confirm forgery without human review."
            )

    comparisons.append(
        FieldComparison(
            field_name="Full Name",
            extracted_value=fields.full_name.display_value,
            registry_value=record.full_name,
            status=name_status,
            confidence=fields.full_name.confidence,
            similarity=round(name_sim, 3) if not fields.full_name.is_unknown else None,
            note=name_note,
        )
    )

    # 3. Department comparison
    reg_dept_norm = normalize_text(record.department)
    if fields.department.is_unknown or not fields.department.normalized_value:
        dept_status = "UNKNOWN"
        dept_sim = None
        dept_note = fields.department.reason or "Department not extracted with sufficient confidence."
    else:
        dept_sim = _similarity(fields.department.normalized_value, reg_dept_norm)
        if fields.department.normalized_value == reg_dept_norm or dept_sim >= 0.90:
            dept_status = "MATCH"
            dept_note = "Department matches institutional record."
        elif dept_sim >= 0.72:
            dept_status = "PARTIAL_MATCH"
            dept_note = f"Minor department wording/OCR difference ({dept_sim:.0%} similarity)."
        else:
            dept_status = "MISMATCH"
            dept_note = "Extracted department differs from institutional record."

    comparisons.append(
        FieldComparison(
            field_name="Department",
            extracted_value=fields.department.display_value,
            registry_value=record.department,
            status=dept_status,
            confidence=fields.department.confidence,
            similarity=round(dept_sim, 3) if dept_sim is not None else None,
            note=dept_note,
        )
    )

    # 4. Institution comparison
    reg_inst_norm = normalize_text(record.institution)
    if fields.institution.is_unknown or not fields.institution.normalized_value:
        inst_status = "UNKNOWN"
        inst_sim = None
        inst_note = fields.institution.reason or "Institution name not extracted."
    else:
        inst_sim = _similarity(fields.institution.normalized_value, reg_inst_norm)
        if fields.institution.normalized_value == reg_inst_norm or inst_sim >= 0.88:
            inst_status = "MATCH"
            inst_note = "Institution matches institutional record."
        elif inst_sim >= 0.70:
            inst_status = "PARTIAL_MATCH"
            inst_note = f"Institution text partially matches ({inst_sim:.0%} similarity)."
        else:
            inst_status = "MISMATCH"
            inst_note = "Extracted institution differs from institutional record."

    comparisons.append(
        FieldComparison(
            field_name="Institution",
            extracted_value=fields.institution.display_value,
            registry_value=record.institution,
            status=inst_status,
            confidence=fields.institution.confidence,
            similarity=round(inst_sim, 3) if inst_sim is not None else None,
            note=inst_note,
        )
    )

    # 5. Validity Date comparison
    reg_date_norm = normalize_date(record.valid_until)
    ext_date_norm = fields.valid_until.normalized_value
    if not record.valid_until:
        date_status = "NOT_CHECKED"
        date_note = "No expiry date recorded on issued ID."
    elif fields.valid_until.is_unknown or not ext_date_norm:
        date_status = "UNKNOWN"
        date_note = fields.valid_until.reason or "Validity date not extracted."
    elif ext_date_norm == reg_date_norm or (
        reg_date_norm and ext_date_norm and reg_date_norm.startswith(ext_date_norm)
    ):
        date_status = "MATCH"
        date_note = "Validity date agrees with issued ID record."
    else:
        date_status = "MISMATCH"
        date_note = "Printed validity date differs from issued ID record."

    comparisons.append(
        FieldComparison(
            field_name="Validity Date",
            extracted_value=fields.valid_until.display_value,
            registry_value=record.valid_until or "N/A",
            status=date_status,
            confidence=fields.valid_until.confidence,
            note=date_note,
        )
    )

    # Determine overall registry match state
    expired_by_date = _is_date_expired(record.valid_until, ref_date)
    rec_status = record.status.strip().lower()

    if rec_status == "revoked":
        match_status = RegistryMatchStatus.REVOKED
        reason_suffix = (
            f" ({record.revocation_reason})" if record.revocation_reason else ""
        )
        summary = (
            f"ID {record.student_id} is explicitly marked REVOKED in Supabase PostgreSQL{reason_suffix}."
        )
    elif high_conf_name_conflict:
        match_status = RegistryMatchStatus.FIELD_CONFLICT
        summary = (
            f"Authoritative identity contradiction: ID {record.student_id} is registered to "
            "a different individual in Supabase PostgreSQL than the name extracted from the card."
        )
    elif rec_status == "expired" or expired_by_date:
        match_status = RegistryMatchStatus.EXPIRED
        summary = (
            f"Issued ID for {record.student_id} is EXPIRED (valid until {record.valid_until or 'unspecified'}). "
            "Expired cards may be invalid for access but are not automatically forged."
        )
    elif rec_status == "inactive":
        match_status = RegistryMatchStatus.INACTIVE
        summary = (
            f"Issued ID for {record.student_id} is marked INACTIVE in Supabase PostgreSQL."
        )
    elif name_status == "MISMATCH":
        match_status = RegistryMatchStatus.FIELD_CONFLICT
        summary = (
            f"Name extracted for ID {record.student_id} does not match the record, "
            "though OCR confidence requires manual verification."
        )
    elif (
        name_status == "MATCH"
        and dept_status in ("MATCH", "UNKNOWN", "NOT_CHECKED")
        and inst_status in ("MATCH", "UNKNOWN", "NOT_CHECKED")
        and date_status in ("MATCH", "UNKNOWN", "NOT_CHECKED")
    ):
        match_status = RegistryMatchStatus.EXACT_MATCH
        summary = (
            f"Exact active record match confirmed in Supabase PostgreSQL for ID "
            f"{record.student_id} ({record.record_type})."
        )
    else:
        match_status = RegistryMatchStatus.PARTIAL_MATCH
        summary = (
            f"ID {record.student_id} exists in Supabase PostgreSQL, but one or more fields "
            "are missing, uncertain, or partially mismatched."
        )

    return RegistryResult(
        match_status=match_status,
        record=record,
        field_comparisons=comparisons,
        high_confidence_name_conflict=high_conf_name_conflict,
        is_expired_by_date=expired_by_date,
        summary=summary,
        registry_available=True,
    )


def lookup_registry(
    fields: ExtractedFields,
    client: Client | None = None,
    decision_config: DecisionConfig | None = None,
    supabase_config: SupabaseConfig | None = None,
    reference_date: date | None = None,
) -> RegistryResult:
    """Verify extracted ID fields against Supabase PostgreSQL (`students` + `issued_ids`).

    Uses student_id / card_number strictly as the primary lookup key (never name-only matching).
    Honest failure: if Supabase is unconfigured or unreachable, returns `UNAVAILABLE`.
    """
    cfg_sb = supabase_config or DEFAULT_CONFIG.supabase

    try:
        sb = _resolve_client(client)
    except (SupabaseConfigError, SupabaseDatabaseError) as exc:
        return RegistryResult(
            match_status=RegistryMatchStatus.UNAVAILABLE,
            registry_available=False,
            error_message=str(exc),
            summary=(
                "Supabase PostgreSQL registry is not configured or unavailable. "
                "Configure SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in `.env`."
            ),
        )

    if fields.student_id.is_unknown or not fields.student_id.normalized_value:
        return RegistryResult(
            match_status=RegistryMatchStatus.UNKNOWN,
            summary=(
                "No reliable ID number was extracted from the card; Supabase database "
                "lookup could not be completed."
            ),
            registry_available=True,
        )

    try:
        record = get_student_record(
            fields.student_id.normalized_value,
            client=sb,
            supabase_config=cfg_sb,
        )
    except SupabaseDatabaseError as exc:
        return RegistryResult(
            match_status=RegistryMatchStatus.UNAVAILABLE,
            registry_available=False,
            error_message=str(exc),
            summary=(
                "Supabase PostgreSQL query failed; manual verification is required. "
                "Verify network access and that `supabase/schema.sql` has been applied."
            ),
        )

    if record is None:
        return RegistryResult(
            match_status=RegistryMatchStatus.NOT_FOUND,
            record=None,
            field_comparisons=[
                FieldComparison(
                    field_name="ID Number",
                    extracted_value=fields.student_id.display_value,
                    registry_value=None,
                    status="MISMATCH",
                    confidence=fields.student_id.confidence,
                    note="ID number not present in Supabase PostgreSQL `students`/`issued_ids`.",
                )
            ],
            summary=(
                "No matching record found in the Supabase institutional registry. "
                "Absence from the database alone is not proof of forgery."
            ),
            registry_available=True,
        )

    return evaluate_registry_record(
        fields=fields,
        record=record,
        decision_config=decision_config,
        reference_date=reference_date,
    )
