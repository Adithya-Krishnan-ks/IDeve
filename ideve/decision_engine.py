"""Deterministic, priority-ordered three-way classification engine for IDeve.

Assigns GENUINE, SUSPICIOUS, or FAKE strictly according to the PRD/TRD policy:
- Priority 1 (FAKE): High-confidence authoritative contradiction (revoked record
  with high-confidence ID read, or confirmed ID-to-person mismatch).
- Priority 2 (SUSPICIOUS): Missing record, expired/inactive record, low OCR
  confidence, poor image quality, unavailable registry, or non-conclusive visual
  / template anomalies.
- Priority 3 (GENUINE): Authoritative active exact match, required fields agree,
  adequate image quality, and no unresolved contradiction or warning.

Guardrail: A missing database record, expired date, blur/glare/cropping, OCR
failure, or single visual anomaly NEVER triggers FAKE on its own.
"""

from __future__ import annotations

from ideve.config import DEFAULT_CONFIG, DecisionConfig
from ideve.schemas import (
    CheckStatus,
    ClassificationStatus,
    DecisionResult,
    EvidenceBundle,
    RegistryMatchStatus,
)


def classify(
    evidence: EvidenceBundle,
    config: DecisionConfig | None = None,
) -> DecisionResult:
    """Evaluate structured evidence and return a transparent three-way decision."""
    cfg = config or DEFAULT_CONFIG.decision
    fields = evidence.fields
    registry = evidence.registry
    checks = evidence.checks

    reasons: list[str] = []
    rule_ids: list[str] = []

    id_conf = fields.student_id.confidence if fields.student_id.confidence is not None else 0.0
    name_conf = fields.full_name.confidence if fields.full_name.confidence is not None else 0.0

    quality_fails = [
        c for c in checks if c.status == CheckStatus.FAIL and c.category in ("image_quality", "geometry")
    ]
    visual_warnings = [
        c for c in checks if c.status == CheckStatus.WARNING and c.category in ("image_quality", "geometry")
    ]
    template_warnings = [
        c for c in checks if c.status in (CheckStatus.WARNING, CheckStatus.FAIL) and c.category == "template"
    ]

    # ------------------------------------------------------------------
    # PRIORITY 1: High-confidence authoritative contradiction -> FAKE
    # ------------------------------------------------------------------
    if (
        registry.match_status == RegistryMatchStatus.REVOKED
        and registry.record is not None
        and not fields.student_id.is_unknown
        and id_conf >= cfg.authoritative_confidence_threshold
    ):
        rule_ids.append("R1_REVOKED_RECORD")
        reasons.append(
            f"Authoritative registry contradiction: ID {registry.record.student_id} is explicitly "
            f"marked REVOKED in the institutional database (ID OCR confidence {id_conf:.0%})."
        )
        if registry.high_confidence_name_conflict:
            rule_ids.append("R1_IDENTITY_CONTRADICTION")
            reasons.append(
                "Extracted cardholder name also contradicts the name registered to this ID."
            )
        return DecisionResult(
            status=ClassificationStatus.FAKE,
            short_explanation=(
                "Strong authoritative evidence indicates this ID is invalid: the unique ID "
                "number is explicitly marked revoked in the institutional registry."
            ),
            reasons=reasons,
            next_action=(
                "Do not grant access automatically. Escalate to authorised campus security or "
                "the issuing office and follow institutional verification procedures."
            ),
            rule_ids=rule_ids,
            risk_score=None,
        )

    if (
        registry.high_confidence_name_conflict
        and registry.record is not None
        and not fields.student_id.is_unknown
        and not fields.full_name.is_unknown
    ):
        rule_ids.append("R1_IDENTITY_CONTRADICTION")
        reasons.append(
            f"Authoritative ID-to-person contradiction: ID {registry.record.student_id} belongs to "
            f"'{registry.record.full_name}' in the institutional registry, but the card displays "
            f"'{fields.full_name.display_value}' (ID OCR {id_conf:.0%}, Name OCR {name_conf:.0%})."
        )
        for comp in registry.field_comparisons:
            if comp.field_name not in ("ID Number", "Full Name") and comp.status == "MISMATCH":
                reasons.append(
                    f"Corroborating mismatch in {comp.field_name}: card shows '{comp.extracted_value}' "
                    f"vs registry '{comp.registry_value}'."
                )
        return DecisionResult(
            status=ClassificationStatus.FAKE,
            short_explanation=(
                "Strong authoritative contradiction detected: the unique ID number is registered "
                "to a different individual in the institutional database."
            ),
            reasons=reasons,
            next_action=(
                "Escalate immediately to authorised campus staff or the issuing office. "
                "Verify physical identity through official records before taking adverse action."
            ),
            rule_ids=rule_ids,
            risk_score=None,
        )

    # Optional Rule 4: Institution-approved multi-indicator rule (disabled by default)
    if cfg.enable_approved_multi_indicator_fake_rule and evidence.institution_approved_strict_rule:
        strong_failures = [c for c in checks if c.status == CheckStatus.FAIL]
        if len(strong_failures) >= cfg.min_independent_strong_indicators_for_fake:
            rule_ids.append("R4_APPROVED_MULTI_INDICATOR")
            for chk in strong_failures:
                reasons.append(f"Approved indicator failure ({chk.display_name}): {chk.evidence}")
            return DecisionResult(
                status=ClassificationStatus.FAKE,
                short_explanation=(
                    "Multiple independent institution-approved forgery indicators failed simultaneously."
                ),
                reasons=reasons,
                next_action=(
                    "Escalate to authorised staff for manual inspection under approved institutional policy."
                ),
                rule_ids=rule_ids,
                risk_score=None,
            )

    # ------------------------------------------------------------------
    # PRIORITY 2: Inconclusive, missing, expired, low quality, or warnings -> SUSPICIOUS
    # ------------------------------------------------------------------
    suspicious_triggers: list[tuple[str, str]] = []

    if not fields.ocr_available:
        suspicious_triggers.append(
            (
                "R2_OCR_UNAVAILABLE",
                f"OCR text extraction could not complete ({fields.ocr_error or 'engine unavailable'}). "
                "Cannot verify card fields automatically.",
            )
        )

    if not registry.registry_available or registry.match_status == RegistryMatchStatus.UNAVAILABLE:
        suspicious_triggers.append(
            (
                "R2_REGISTRY_UNAVAILABLE",
                registry.error_message
                or "Authorised institutional database is unavailable for record lookup.",
            )
        )

    if fields.student_id.is_unknown:
        suspicious_triggers.append(
            (
                "R2_ID_UNKNOWN",
                "ID number could not be extracted with sufficient OCR confidence "
                f"({fields.student_id.reason or 'marked UNKNOWN'}).",
            )
        )
    elif registry.match_status == RegistryMatchStatus.NOT_FOUND:
        suspicious_triggers.append(
            (
                "R2_NOT_FOUND",
                f"No matching record found for ID '{fields.student_id.display_value}' in the "
                "authorised demo registry. Absence from the demo database is not proof of forgery.",
            )
        )
    elif registry.match_status == RegistryMatchStatus.REVOKED:
        suspicious_triggers.append(
            (
                "R2_REVOKED_LOW_CONF",
                f"ID '{fields.student_id.display_value}' matches a revoked record, but OCR confidence "
                f"({id_conf:.0%}) is below the authoritative threshold ({cfg.authoritative_confidence_threshold:.0%}). "
                "Manual verification required to rule out an OCR misread.",
            )
        )
    elif registry.match_status == RegistryMatchStatus.EXPIRED:
        suspicious_triggers.append(
            (
                "R2_EXPIRED_RECORD",
                f"Record for ID '{registry.record.student_id if registry.record else fields.student_id.display_value}' "
                "is EXPIRED (access invalid). Expiration requires manual verification and does not "
                "automatically indicate a forged card.",
            )
        )
    elif registry.match_status == RegistryMatchStatus.INACTIVE:
        suspicious_triggers.append(
            (
                "R2_INACTIVE_RECORD",
                f"Record for ID '{registry.record.student_id if registry.record else fields.student_id.display_value}' "
                "is marked INACTIVE in the institutional registry.",
            )
        )
    elif registry.match_status == RegistryMatchStatus.FIELD_CONFLICT:
        suspicious_triggers.append(
            (
                "R2_UNCONFIRMED_CONFLICT",
                "Extracted cardholder name differs from the institutional record, but OCR confidence "
                "is insufficient to confirm forgery without human review.",
            )
        )
    elif registry.match_status == RegistryMatchStatus.PARTIAL_MATCH:
        mismatched = [
            f"{c.field_name} ({c.status.lower().replace('_', ' ')})"
            for c in registry.field_comparisons
            if c.status in ("MISMATCH", "PARTIAL_MATCH", "UNKNOWN")
        ]
        detail = ", ".join(mismatched) if mismatched else "one or more fields could not be fully matched"
        suspicious_triggers.append(
            (
                "R2_PARTIAL_MATCH",
                f"ID matched the institutional registry, but verification is partial ({detail}).",
            )
        )

    if fields.full_name.is_unknown and registry.match_status not in (
        RegistryMatchStatus.NOT_FOUND,
        RegistryMatchStatus.UNKNOWN,
        RegistryMatchStatus.UNAVAILABLE,
    ):
        suspicious_triggers.append(
            (
                "R2_NAME_UNKNOWN",
                "Cardholder name was missing or below OCR confidence threshold; identity cannot be confirmed.",
            )
        )

    for chk in quality_fails:
        suspicious_triggers.append(
            (
                f"R2_QUALITY_FAIL_{chk.name.upper()}",
                f"Image quality issue ({chk.display_name}): {chk.evidence}",
            )
        )

    for chk in visual_warnings:
        suspicious_triggers.append(
            (
                f"R2_VISUAL_WARN_{chk.name.upper()}",
                f"Non-conclusive visual warning ({chk.display_name}): {chk.evidence}",
            )
        )

    for chk in template_warnings:
        suspicious_triggers.append(
            (
                "R2_TEMPLATE_WARNING",
                f"Non-conclusive template deviation ({chk.display_name}): {chk.evidence}",
            )
        )

    if suspicious_triggers:
        for rid, msg in suspicious_triggers:
            if rid not in rule_ids:
                rule_ids.append(rid)
            if msg not in reasons:
                reasons.append(msg)

        # Tailor short explanation and next action cleanly to the primary reason
        primary_rule = rule_ids[0]
        if primary_rule == "R2_NOT_FOUND":
            short_exp = (
                "Verification is inconclusive: no matching record was found in the authorised "
                "demo registry. Missing records alone do not prove forgery."
            )
            next_action = (
                "Do not reject automatically. Inspect the physical ID card and confirm the "
                "holder's status with the issuing office or official student/staff register."
            )
        elif primary_rule == "R2_EXPIRED_RECORD":
            short_exp = (
                "Cardholder record is expired (invalid for current access), not proven forged."
            )
            next_action = (
                "Verify current enrolment or employment status with the issuing office and "
                "advise the holder to renew the expired ID card."
            )
        elif primary_rule.startswith("R2_QUALITY_FAIL") or primary_rule == "R2_ID_UNKNOWN":
            short_exp = (
                "Verification is inconclusive due to poor image quality or uncertain OCR extraction."
            )
            next_action = (
                "Request a clearer, well-lit, uncropped photograph of the ID card or verify "
                "the physical card manually against institutional records."
            )
        else:
            short_exp = (
                "Verification is inconclusive due to partial data agreement or non-conclusive "
                "visual/template warnings."
            )
            next_action = (
                "Do not make an adverse decision automatically. Perform manual visual inspection "
                "and cross-check details against the official institutional register."
            )

        return DecisionResult(
            status=ClassificationStatus.SUSPICIOUS,
            short_explanation=short_exp,
            reasons=reasons,
            next_action=next_action,
            rule_ids=rule_ids,
            risk_score=None,
        )

    # ------------------------------------------------------------------
    # PRIORITY 3: Authoritative exact match + adequate quality -> GENUINE
    # ------------------------------------------------------------------
    if registry.match_status == RegistryMatchStatus.EXACT_MATCH and registry.record is not None:
        rule_ids.append("R3_AUTHORITATIVE_EXACT_MATCH")
        reasons.append(
            f"Authoritative registry record matched for ID {registry.record.student_id} "
            f"({registry.record.record_type}, status: active)."
        )
        reasons.append(
            f"Extracted cardholder name '{fields.full_name.display_value}' agrees with the "
            f"institutional record (OCR confidence {name_conf:.0%})."
        )
        passed_checks = [c.display_name for c in checks if c.status == CheckStatus.PASS]
        if passed_checks:
            reasons.append(
                f"Image quality and layout checks passed ({len(passed_checks)} checks: "
                + ", ".join(passed_checks)
                + ")."
            )
        not_avail = [c.display_name for c in checks if c.status == CheckStatus.NOT_AVAILABLE]
        if not_avail:
            reasons.append(
                "Unavailable optional checks (not blocking provisional verification): "
                + ", ".join(not_avail)
                + "."
            )

        return DecisionResult(
            status=ClassificationStatus.GENUINE,
            short_explanation=(
                "Provisional screening passed: extracted fields match an active institutional "
                "record and image quality checks passed without critical anomalies."
            ),
            reasons=reasons,
            next_action=(
                "Provisionally verified under screening rules. Proceed under standard campus "
                "visual-inspection policy."
            ),
            rule_ids=rule_ids,
            risk_score=None,
        )

    # Defensive fallback (should never be reached, always fails safe to SUSPICIOUS)
    return DecisionResult(
        status=ClassificationStatus.SUSPICIOUS,
        short_explanation="Verification could not be completed conclusively.",
        reasons=["Insufficient corroborating evidence to assign GENUINE or FAKE."],
        next_action="Verify the physical ID card manually with the issuing office.",
        rule_ids=["R2_FALLBACK_INCONCLUSIVE"],
        risk_score=None,
    )
