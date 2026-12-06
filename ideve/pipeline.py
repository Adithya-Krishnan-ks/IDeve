"""End-to-end processing pipeline for IDeve.

Orchestrates validation, preprocessing, OCR, field extraction, Supabase
PostgreSQL registry lookup, visual/template checks, three-way classification,
and privacy-preserving verification logging into a single AnalysisResult.
"""

from __future__ import annotations

import time
from datetime import date
from typing import Any, Callable

from supabase import Client

from ideve.config import AppConfig, DEFAULT_CONFIG
from ideve.decision_engine import classify
from ideve.field_parser import extract_fields
from ideve.image_checks import run_image_checks
from ideve.image_preprocess import preprocess_image, validate_upload
from ideve.ocr_service import OCRError, run_ocr
from ideve.registry import log_verification_result, lookup_registry
from ideve.schemas import (
    AnalysisResult,
    CheckStatus,
    EvidenceBundle,
    ExtractedFields,
    FieldValue,
    OCRDetection,
    PipelineStepTrace,
    PreprocessResult,
)
from ideve.template_checks import load_template_config


def _empty_fields_for_ocr_error(error_msg: str) -> ExtractedFields:
    unknown = FieldValue(
        raw_value=None,
        normalized_value=None,
        confidence=None,
        is_unknown=True,
        reason="OCR engine unavailable.",
    )
    return ExtractedFields(
        student_id=unknown,
        full_name=unknown,
        department=unknown,
        institution=unknown,
        valid_until=unknown,
        raw_lines=[],
        mean_confidence=None,
        ocr_available=False,
        ocr_error=error_msg,
    )


def analyse_id(
    file_bytes: bytes,
    filename: str,
    supabase_client: Client | None = None,
    template_config: dict[str, Any] | None = None,
    load_default_template: bool = True,
    config: AppConfig | None = None,
    ocr_runner: Callable[[PreprocessResult], list[OCRDetection]] | None = None,
    reference_date: date | None = None,
    persist_log: bool = True,
) -> AnalysisResult:
    """Execute the full IDeve screening pipeline on uploaded image bytes.

    Raises:
        ValidationError: If the uploaded image fails validation (caller displays
            a clean error message without crashing).
    """
    cfg = config or DEFAULT_CONFIG
    pipeline_start = time.perf_counter()
    steps: list[PipelineStepTrace] = []

    # Step 1: Validate & Preprocess image
    t0 = time.perf_counter()
    validated = validate_upload(file_bytes, filename, config=cfg.upload)
    preprocess = preprocess_image(validated, config=cfg.preprocess)
    t1 = time.perf_counter()
    steps.append(
        PipelineStepTrace(
            step_number=1,
            title="Upload Validation & OpenCV Preprocessing",
            status="DONE",
            detail=(
                f"Validated {validated.image_format} ({validated.width}×{validated.height}px, "
                f"{validated.size_bytes / 1024:.1f} KB). "
                + ("Card boundary isolated." if preprocess.card_boundary_detected else "Full-frame analysis.")
            ),
            elapsed_ms=round((t1 - t0) * 1000.0, 1),
        )
    )

    # Step 2: OCR & Structured Field Extraction
    t0 = time.perf_counter()
    detections: list[OCRDetection] = []
    ocr_step_status = "DONE"
    try:
        if ocr_runner is not None:
            detections = ocr_runner(preprocess)
        else:
            detections = run_ocr(preprocess, config=cfg.ocr)
        fields = extract_fields(
            detections,
            field_config=cfg.field_patterns,
            ocr_config=cfg.ocr,
        )
        extracted_count = sum(
            0 if fv.is_unknown else 1
            for fv in (
                fields.student_id,
                fields.full_name,
                fields.department,
                fields.institution,
                fields.valid_until,
            )
        )
        ocr_detail = (
            f"Detected {len(detections)} text regions; extracted {extracted_count}/5 fields "
            f"(mean confidence {fields.mean_confidence:.0%})."
            if fields.mean_confidence is not None
            else f"Detected {len(detections)} text regions; extracted {extracted_count}/5 fields."
        )
        if extracted_count == 0:
            ocr_step_status = "WARNING"
    except OCRError as exc:
        fields = _empty_fields_for_ocr_error(str(exc))
        ocr_step_status = "ERROR"
        ocr_detail = f"OCR unavailable: {exc}"
    t1 = time.perf_counter()
    steps.append(
        PipelineStepTrace(
            step_number=2,
            title="OCR & Information Extraction",
            status=ocr_step_status,
            detail=ocr_detail,
            elapsed_ms=round((t1 - t0) * 1000.0, 1),
        )
    )

    # Step 3: Supabase PostgreSQL Institutional Registry Verification
    t0 = time.perf_counter()
    registry = lookup_registry(
        fields,
        client=supabase_client,
        decision_config=cfg.decision,
        supabase_config=cfg.supabase,
        reference_date=reference_date,
    )
    t1 = time.perf_counter()
    reg_step_status = (
        "DONE"
        if registry.match_status.value == "EXACT_MATCH"
        else ("ERROR" if not registry.registry_available else "WARNING")
    )
    steps.append(
        PipelineStepTrace(
            step_number=3,
            title="Supabase PostgreSQL Verification",
            status=reg_step_status,
            detail=f"Outcome: {registry.match_status.value}.",
            elapsed_ms=round((t1 - t0) * 1000.0, 1),
        )
    )

    # Step 4: Visual, Image-Quality & Template Checks
    t0 = time.perf_counter()
    effective_template = (
        template_config
        if template_config is not None
        else (load_template_config(cfg.default_template_path) if load_default_template else None)
    )
    checks = run_image_checks(
        preprocess,
        template_config=effective_template,
        config=cfg.image_checks,
    )
    t1 = time.perf_counter()
    pass_cnt = sum(1 for c in checks if c.status == CheckStatus.PASS)
    warn_cnt = sum(1 for c in checks if c.status == CheckStatus.WARNING)
    fail_cnt = sum(1 for c in checks if c.status == CheckStatus.FAIL)
    vis_step_status = "DONE" if (warn_cnt == 0 and fail_cnt == 0) else "WARNING"
    steps.append(
        PipelineStepTrace(
            step_number=4,
            title="Visual & Image-Quality Analysis",
            status=vis_step_status,
            detail=f"{pass_cnt} passed, {warn_cnt} warnings, {fail_cnt} failed.",
            elapsed_ms=round((t1 - t0) * 1000.0, 1),
        )
    )

    # Step 5: Deterministic Three-Way Classification Engine + Supabase Audit Log
    t0 = time.perf_counter()
    strict_rule = bool(
        effective_template and effective_template.get("institution_approved_strict_fake_rule", False)
    )
    evidence = EvidenceBundle(
        fields=fields,
        registry=registry,
        checks=checks,
        template_configured=effective_template is not None,
        institution_approved_strict_rule=strict_rule,
    )
    decision = classify(evidence, config=cfg.decision)
    t1 = time.perf_counter()

    total_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 1)
    result = AnalysisResult(
        status=decision.status,
        short_explanation=decision.short_explanation,
        reasons=decision.reasons,
        next_action=decision.next_action,
        rule_ids=decision.rule_ids,
        fields=fields,
        registry=registry,
        checks=checks,
        detections=detections,
        preprocess=preprocess,
        validated=validated,
        steps=steps,
        total_elapsed_ms=total_ms,
        risk_score=decision.risk_score,
        verification_log_id=None,
    )

    log_note = ""
    if persist_log and registry.registry_available:
        log_id = log_verification_result(
            result,
            client=supabase_client,
            supabase_config=cfg.supabase,
        )
        result.verification_log_id = log_id
        if log_id:
            log_note = f" Logged to Supabase verification_logs ({log_id[:8]}…)."

    steps.append(
        PipelineStepTrace(
            step_number=5,
            title="Rule-Based Decision Engine",
            status="DONE",
            detail=(
                f"Assigned classification: {decision.status.value} "
                f"({', '.join(decision.rule_ids)}).{log_note}"
            ),
            elapsed_ms=round((t1 - t0) * 1000.0, 1),
        )
    )

    result.total_elapsed_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 1)
    return result
