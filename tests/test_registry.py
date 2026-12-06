"""Tests for Supabase PostgreSQL registry verification and CRUD operations.

Important:
- Pure comparison logic (`evaluate_registry_record`) and unconfigured-env
  error handling run offline with zero mocked Supabase responses.
- Live Supabase CRUD & verification tests run automatically against real
  Supabase PostgreSQL when `.env` credentials are configured and tables exist;
  otherwise they are explicitly skipped (never mocked).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ideve.field_parser import normalize_date, normalize_id, normalize_name, normalize_text
from ideve.registry import (
    delete_registry_record,
    evaluate_registry_record,
    get_student_record,
    insert_student_record,
    lookup_registry,
    update_issued_id_status,
    update_student_record,
)
from ideve.schemas import ExtractedFields, FieldValue, RegistryMatchStatus, RegistryRecord
from ideve.supabase_client import (
    SupabaseConfigError,
    check_supabase_connection,
    get_supabase_credentials,
    is_supabase_configured,
    reset_cached_client,
)

_LIVE_SUPABASE_OK, _LIVE_SUPABASE_MSG = check_supabase_connection()


def _fv(value: str | None, normalizer, conf: float = 0.94, unknown: bool = False) -> FieldValue:
    if unknown or value is None:
        return FieldValue(raw_value=None, normalized_value=None, confidence=conf, is_unknown=True)
    return FieldValue(
        raw_value=value,
        normalized_value=normalizer(value),
        confidence=conf,
        is_unknown=False,
    )


def _make_fields(
    student_id: str | None = "STU-001",
    full_name: str | None = "Aarav Menon",
    department: str | None = "Information Technology",
    institution: str | None = "Crestview Institute of Technology",
    valid_until: str | None = "2027-08-31",
    id_conf: float = 0.95,
    name_conf: float = 0.94,
) -> ExtractedFields:
    return ExtractedFields(
        student_id=_fv(student_id, normalize_id, conf=id_conf, unknown=student_id is None),
        full_name=_fv(full_name, normalize_name, conf=name_conf, unknown=full_name is None),
        department=_fv(department, normalize_text, conf=0.90, unknown=department is None),
        institution=_fv(institution, normalize_text, conf=0.90, unknown=institution is None),
        valid_until=_fv(valid_until, normalize_date, conf=0.90, unknown=valid_until is None),
    )


def _record(
    student_id: str = "STU-001",
    full_name: str = "Aarav Menon",
    department: str = "Information Technology",
    institution: str = "Crestview Institute of Technology",
    valid_until: str | None = "2027-08-31",
    status: str = "active",
    record_type: str = "student",
) -> RegistryRecord:
    return RegistryRecord(
        student_id=student_id,
        full_name=full_name,
        department=department,
        institution=institution,
        valid_until=valid_until,
        status=status,
        record_type=record_type,
        card_number=student_id,
    )


# ---------------------------------------------------------------------------
# 1. Pure Field-Comparison & Evaluation Logic (No DB Mocking)
# ---------------------------------------------------------------------------


def test_evaluate_exact_match_and_leading_zero() -> None:
    res = evaluate_registry_record(
        _make_fields(),
        _record(),
        reference_date=date(2026, 12, 6),
    )
    assert res.match_status == RegistryMatchStatus.EXACT_MATCH
    assert res.record is not None and res.record.student_id == "STU-001"
    assert res.high_confidence_name_conflict is False

    lz_res = evaluate_registry_record(
        _make_fields(
            student_id="00412",
            full_name="Rohan Kulkarni",
            department="Mechanical Engineering",
            valid_until="2027-06-30",
        ),
        _record(
            student_id="00412",
            full_name="Rohan Kulkarni",
            department="Mechanical Engineering",
            valid_until="2027-06-30",
        ),
        reference_date=date(2026, 12, 6),
    )
    assert lz_res.match_status == RegistryMatchStatus.EXACT_MATCH
    assert lz_res.record is not None and lz_res.record.student_id == "00412"


def test_evaluate_high_vs_low_confidence_name_conflict() -> None:
    reg_stu2 = _record(student_id="STU-002", full_name="Diya Kapoor", department="Computer Science")

    high_res = evaluate_registry_record(
        _make_fields(student_id="STU-002", full_name="Kabir Malhotra", id_conf=0.93, name_conf=0.92),
        reg_stu2,
    )
    assert high_res.match_status == RegistryMatchStatus.FIELD_CONFLICT
    assert high_res.high_confidence_name_conflict is True

    low_res = evaluate_registry_record(
        _make_fields(student_id="STU-002", full_name="Kabir Malhotra", id_conf=0.93, name_conf=0.61),
        reg_stu2,
    )
    assert low_res.match_status == RegistryMatchStatus.FIELD_CONFLICT
    assert low_res.high_confidence_name_conflict is False


def test_evaluate_revoked_expired_and_inactive_records() -> None:
    rev = evaluate_registry_record(
        _make_fields(student_id="STU-004", full_name="Neha Deshmukh", department="Electrical Engineering"),
        _record(student_id="STU-004", full_name="Neha Deshmukh", department="Electrical Engineering", status="revoked"),
    )
    assert rev.match_status == RegistryMatchStatus.REVOKED

    exp = evaluate_registry_record(
        _make_fields(
            student_id="STU-005",
            full_name="Siddharth Rao",
            department="Mechanical Engineering",
            valid_until="2025-06-30",
        ),
        _record(
            student_id="STU-005",
            full_name="Siddharth Rao",
            department="Mechanical Engineering",
            valid_until="2025-06-30",
            status="expired",
        ),
        reference_date=date(2026, 12, 6),
    )
    assert exp.match_status == RegistryMatchStatus.EXPIRED
    assert exp.is_expired_by_date is True

    inact = evaluate_registry_record(
        _make_fields(
            student_id="STF-2025-102",
            full_name="Rajesh Verma",
            department="Campus Security",
            valid_until="2026-01-15",
        ),
        _record(
            student_id="STF-2025-102",
            full_name="Rajesh Verma",
            department="Campus Security",
            valid_until="2026-01-15",
            status="inactive",
            record_type="staff",
        ),
        reference_date=date(2025, 12, 1),
    )
    assert inact.match_status == RegistryMatchStatus.INACTIVE


# ---------------------------------------------------------------------------
# 2. Honest Unconfigured Credential Handling (No Fake Connection)
# ---------------------------------------------------------------------------


def test_missing_supabase_env_raises_and_lookup_reports_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    reset_cached_client()

    empty_env = tmp_path / ".env"
    empty_env.write_text("SUPABASE_URL=\nSUPABASE_SERVICE_ROLE_KEY=\n", encoding="utf-8")

    ok, msg = is_supabase_configured(env_path=empty_env)
    assert ok is False
    assert "SUPABASE_URL" in msg

    with pytest.raises(SupabaseConfigError):
        get_supabase_credentials(env_path=empty_env)

    # lookup_registry must fail safely to UNAVAILABLE instead of mocking or crashing
    res = lookup_registry(_make_fields())
    if not _LIVE_SUPABASE_OK:
        assert res.match_status == RegistryMatchStatus.UNAVAILABLE
        assert res.registry_available is False


# ---------------------------------------------------------------------------
# 3. Live Supabase PostgreSQL CRUD & Lookup Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _LIVE_SUPABASE_OK,
    reason=f"Live Supabase PostgreSQL not connected: {_LIVE_SUPABASE_MSG}",
)
def test_live_supabase_crud_and_verification_roundtrip() -> None:
    test_id = "TEST-SB-00991"
    delete_registry_record(test_id)
    try:
        # Insert
        inserted = insert_student_record(
            _record(
                student_id=test_id,
                full_name="Priya Deshpande",
                department="Data Science",
                valid_until="2028-06-30",
                status="active",
            )
        )
        assert inserted.student_id == test_id

        # Retrieve
        fetched = get_student_record(test_id)
        assert fetched is not None
        assert fetched.full_name == "Priya Deshpande"
        assert fetched.status == "active"

        # Verify EXACT_MATCH via lookup_registry
        verify_ok = lookup_registry(
            _make_fields(
                student_id=test_id,
                full_name="Priya Deshpande",
                department="Data Science",
                valid_until="2028-06-30",
            ),
            reference_date=date(2026, 12, 6),
        )
        assert verify_ok.match_status == RegistryMatchStatus.EXACT_MATCH

        # Update student metadata & revoke issued ID
        assert update_student_record(test_id, department="Artificial Intelligence") is True
        assert update_issued_id_status(test_id, status="revoked", revocation_reason="Test revoke") is True

        verify_revoked = lookup_registry(
            _make_fields(student_id=test_id, full_name="Priya Deshpande"),
            reference_date=date(2026, 12, 6),
        )
        assert verify_revoked.match_status == RegistryMatchStatus.REVOKED
    finally:
        delete_registry_record(test_id)
