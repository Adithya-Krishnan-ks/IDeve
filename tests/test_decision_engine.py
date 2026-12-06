"""Unit tests for the deterministic three-way classification engine.

Verifies all priority rules and explicitly enforces the PRD/TRD safety guardrails:
missing records, expired cards, poor image quality, OCR failures, and single
visual/template anomalies must NEVER trigger FAKE.
"""

from __future__ import annotations

from ideve.decision_engine import classify
from ideve.schemas import (
    CheckResult,
    CheckStatus,
    ClassificationStatus,
    EvidenceBundle,
    ExtractedFields,
    FieldValue,
    RegistryMatchStatus,
    RegistryRecord,
    RegistryResult,
)


def _ok_fields(id_conf: float = 0.95, name_conf: float = 0.93) -> ExtractedFields:
    return ExtractedFields(
        student_id=FieldValue("STU001", "STU001", id_conf, is_unknown=False),
        full_name=FieldValue("Aarav Menon", "aarav menon", name_conf, is_unknown=False),
        department=FieldValue("Information Technology", "information technology", 0.91, is_unknown=False),
        institution=FieldValue(
            "Crestview Institute of Technology",
            "crestview institute of technology",
            0.94,
            is_unknown=False,
        ),
        valid_until=FieldValue("2027-08-31", "2027-08-31", 0.92, is_unknown=False),
        ocr_available=True,
    )


def _pass_checks() -> list[CheckResult]:
    return [
        CheckResult("blur_sharpness", "Blur & Sharpness", "image_quality", CheckStatus.PASS, "Sharp"),
        CheckResult("resolution", "Resolution", "image_quality", CheckStatus.PASS, "1000x630"),
        CheckResult("glare_overexposure", "Glare", "image_quality", CheckStatus.PASS, "Balanced"),
        CheckResult("card_boundary_aspect", "Boundary", "geometry", CheckStatus.PASS, "AR 1.59"),
        CheckResult("skew_and_cropping", "Skew", "geometry", CheckStatus.PASS, "0.0 deg"),
        CheckResult("reference_template", "Template", "template", CheckStatus.PASS, "Matched"),
    ]


def _active_record(student_id: str = "STU001", name: str = "Aarav Menon", status: str = "active") -> RegistryRecord:
    return RegistryRecord(
        student_id=student_id,
        full_name=name,
        department="Information Technology",
        institution="Crestview Institute of Technology",
        valid_until="2027-08-31",
        status=status,
        record_type="student",
    )


def test_genuine_path() -> None:
    evidence = EvidenceBundle(
        fields=_ok_fields(),
        registry=RegistryResult(
            match_status=RegistryMatchStatus.EXACT_MATCH,
            record=_active_record(),
        ),
        checks=_pass_checks(),
        template_configured=True,
    )
    decision = classify(evidence)
    assert decision.status == ClassificationStatus.GENUINE
    assert "R3_AUTHORITATIVE_EXACT_MATCH" in decision.rule_ids
    assert decision.risk_score is None


def test_missing_record_is_suspicious_never_fake() -> None:
    evidence = EvidenceBundle(
        fields=_ok_fields(),
        registry=RegistryResult(match_status=RegistryMatchStatus.NOT_FOUND, record=None),
        checks=_pass_checks(),
    )
    decision = classify(evidence)
    assert decision.status == ClassificationStatus.SUSPICIOUS
    assert "R2_NOT_FOUND" in decision.rule_ids


def test_expired_record_is_suspicious_never_fake() -> None:
    evidence = EvidenceBundle(
        fields=_ok_fields(),
        registry=RegistryResult(
            match_status=RegistryMatchStatus.EXPIRED,
            record=_active_record(status="expired"),
            is_expired_by_date=True,
        ),
        checks=_pass_checks(),
    )
    decision = classify(evidence)
    assert decision.status == ClassificationStatus.SUSPICIOUS
    assert "R2_EXPIRED_RECORD" in decision.rule_ids


def test_blur_or_single_visual_warning_never_triggers_fake() -> None:
    checks = _pass_checks()
    checks[0] = CheckResult(
        "blur_sharpness", "Blur & Sharpness", "image_quality", CheckStatus.FAIL, "Heavily blurred"
    )
    evidence = EvidenceBundle(
        fields=_ok_fields(),
        registry=RegistryResult(
            match_status=RegistryMatchStatus.EXACT_MATCH,
            record=_active_record(),
        ),
        checks=checks,
    )
    decision = classify(evidence)
    assert decision.status == ClassificationStatus.SUSPICIOUS

    # Single template warning alone also never forces FAKE
    checks_tpl = _pass_checks()
    checks_tpl[-1] = CheckResult(
        "reference_template", "Template", "template", CheckStatus.WARNING, "Header color differs"
    )
    decision_tpl = classify(
        EvidenceBundle(
            fields=_ok_fields(),
            registry=RegistryResult(
                match_status=RegistryMatchStatus.EXACT_MATCH,
                record=_active_record(),
            ),
            checks=checks_tpl,
        )
    )
    assert decision_tpl.status == ClassificationStatus.SUSPICIOUS


def test_ocr_failure_never_triggers_fake() -> None:
    unknown = FieldValue(None, None, None, is_unknown=True, reason="OCR failed")
    fields = ExtractedFields(
        student_id=unknown,
        full_name=unknown,
        department=unknown,
        institution=unknown,
        valid_until=unknown,
        ocr_available=False,
        ocr_error="Engine error",
    )
    decision = classify(
        EvidenceBundle(
            fields=fields,
            registry=RegistryResult(match_status=RegistryMatchStatus.UNKNOWN),
            checks=_pass_checks(),
        )
    )
    assert decision.status == ClassificationStatus.SUSPICIOUS
    assert "R2_OCR_UNAVAILABLE" in decision.rule_ids


def test_fake_on_high_confidence_identity_contradiction() -> None:
    evidence = EvidenceBundle(
        fields=_ok_fields(id_conf=0.94, name_conf=0.92),
        registry=RegistryResult(
            match_status=RegistryMatchStatus.FIELD_CONFLICT,
            record=_active_record(student_id="STU002", name="Diya Kapoor"),
            high_confidence_name_conflict=True,
        ),
        checks=_pass_checks(),
    )
    decision = classify(evidence)
    assert decision.status == ClassificationStatus.FAKE
    assert "R1_IDENTITY_CONTRADICTION" in decision.rule_ids


def test_fake_on_high_confidence_revoked_but_suspicious_when_low_confidence() -> None:
    revoked_reg = RegistryResult(
        match_status=RegistryMatchStatus.REVOKED,
        record=_active_record(student_id="STU004", name="Neha Deshmukh", status="revoked"),
    )
    high_conf_decision = classify(
        EvidenceBundle(fields=_ok_fields(id_conf=0.92), registry=revoked_reg, checks=_pass_checks())
    )
    assert high_conf_decision.status == ClassificationStatus.FAKE
    assert "R1_REVOKED_RECORD" in high_conf_decision.rule_ids

    low_conf_decision = classify(
        EvidenceBundle(fields=_ok_fields(id_conf=0.62), registry=revoked_reg, checks=_pass_checks())
    )
    assert low_conf_decision.status == ClassificationStatus.SUSPICIOUS
    assert "R2_REVOKED_LOW_CONF" in low_conf_decision.rule_ids
