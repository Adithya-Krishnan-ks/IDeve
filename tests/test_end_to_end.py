"""End-to-end integration tests exercising real EasyOCR + OpenCV + Supabase + Rules.

- Local OCR, OpenCV preprocessing, visual checks, and safe-fallback behavior
  run unconditionally offline.
- Full Supabase-backed classification scenarios run live against real Supabase
  PostgreSQL whenever `.env` credentials are configured and tables are seeded;
  otherwise they are explicitly skipped (never mocked).
"""

from __future__ import annotations

from datetime import date

import pytest

from ideve.config import DEFAULT_CONFIG
from ideve.pipeline import analyse_id
from ideve.registry import list_registry_records
from ideve.schemas import ClassificationStatus, RegistryMatchStatus
from ideve.supabase_client import check_supabase_connection

_LIVE_SUPABASE_OK, _LIVE_SUPABASE_MSG = check_supabase_connection()
_SEEDED_IDS: set[str] = set()
if _LIVE_SUPABASE_OK:
    try:
        _SEEDED_IDS = {r.student_id for r in list_registry_records()}
    except Exception:
        _SEEDED_IDS = set()

_LIVE_DEMO_READY = _LIVE_SUPABASE_OK and {"STU-001", "STU-002", "STU-004", "STU-005", "00412"}.issubset(
    _SEEDED_IDS
)


def _run_sample(filename: str):
    path = DEFAULT_CONFIG.default_samples_dir / filename
    assert path.exists(), f"Missing sample card: {path}"
    return analyse_id(
        file_bytes=path.read_bytes(),
        filename=path.name,
        reference_date=date(2026, 12, 6),
    )


def test_e2e_local_ocr_and_visual_pipeline_without_mocking_db() -> None:
    """Verify real EasyOCR + OpenCV extraction and safe classification regardless of DB state."""
    res = _run_sample("genuine_STU001.png")
    assert res.fields.ocr_available is True
    assert res.fields.student_id.normalized_value == "STU-001"
    assert res.fields.full_name.normalized_value == "aarav menon"
    assert res.risk_score is None

    if _LIVE_DEMO_READY:
        assert res.registry.match_status == RegistryMatchStatus.EXACT_MATCH
        assert res.status == ClassificationStatus.GENUINE
    else:
        # Honest fallback when Supabase is not yet configured/seeded
        assert res.status == ClassificationStatus.SUSPICIOUS


def test_e2e_blurry_card_never_triggers_fake() -> None:
    res = _run_sample("suspicious_blurry_STU001.png")
    assert res.status == ClassificationStatus.SUSPICIOUS


@pytest.mark.skipif(
    not _LIVE_DEMO_READY,
    reason=f"Live seeded Supabase PostgreSQL required ({_LIVE_SUPABASE_MSG})",
)
def test_e2e_scenario_1_genuine_supabase() -> None:
    res = _run_sample("genuine_STU001.png")
    assert res.fields.student_id.normalized_value == "STU-001"
    assert res.registry.match_status == RegistryMatchStatus.EXACT_MATCH
    assert res.status == ClassificationStatus.GENUINE
    assert res.verification_log_id is not None


@pytest.mark.skipif(
    not _LIVE_DEMO_READY,
    reason=f"Live seeded Supabase PostgreSQL required ({_LIVE_SUPABASE_MSG})",
)
def test_e2e_scenario_2_suspicious_not_found_supabase() -> None:
    res = _run_sample("suspicious_unknown_STU999.png")
    assert res.fields.student_id.normalized_value == "STU-999"
    assert res.registry.match_status == RegistryMatchStatus.NOT_FOUND
    assert res.status == ClassificationStatus.SUSPICIOUS
    assert "R2_NOT_FOUND" in res.rule_ids


@pytest.mark.skipif(
    not _LIVE_DEMO_READY,
    reason=f"Live seeded Supabase PostgreSQL required ({_LIVE_SUPABASE_MSG})",
)
def test_e2e_scenario_3_fake_identity_contradiction_supabase() -> None:
    res = _run_sample("fake_conflict_STU002.png")
    assert res.fields.student_id.normalized_value == "STU-002"
    assert res.registry.high_confidence_name_conflict is True
    assert res.status == ClassificationStatus.FAKE
    assert "R1_IDENTITY_CONTRADICTION" in res.rule_ids


@pytest.mark.skipif(
    not _LIVE_DEMO_READY,
    reason=f"Live seeded Supabase PostgreSQL required ({_LIVE_SUPABASE_MSG})",
)
def test_e2e_extra_fake_revoked_supabase() -> None:
    res = _run_sample("fake_revoked_STU004.png")
    assert res.fields.student_id.normalized_value == "STU-004"
    assert res.registry.match_status == RegistryMatchStatus.REVOKED
    assert res.status == ClassificationStatus.FAKE
    assert "R1_REVOKED_RECORD" in res.rule_ids


@pytest.mark.skipif(
    not _LIVE_DEMO_READY,
    reason=f"Live seeded Supabase PostgreSQL required ({_LIVE_SUPABASE_MSG})",
)
def test_e2e_extra_suspicious_expired_never_fake_supabase() -> None:
    res = _run_sample("suspicious_expired_STU005.png")
    assert res.fields.student_id.normalized_value == "STU-005"
    assert res.registry.match_status == RegistryMatchStatus.EXPIRED
    assert res.status == ClassificationStatus.SUSPICIOUS


@pytest.mark.skipif(
    not _LIVE_DEMO_READY,
    reason=f"Live seeded Supabase PostgreSQL required ({_LIVE_SUPABASE_MSG})",
)
def test_e2e_extra_genuine_leading_zero_id_supabase() -> None:
    res = _run_sample("genuine_leading_zero_00412.png")
    assert res.fields.student_id.normalized_value == "00412"
    assert res.registry.match_status == RegistryMatchStatus.EXACT_MATCH
    assert res.status == ClassificationStatus.GENUINE
