"""Structured data models and enums shared across the IDeve pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class ClassificationStatus(str, Enum):
    GENUINE = "GENUINE"
    SUSPICIOUS = "SUSPICIOUS"
    FAKE = "FAKE"


class CheckStatus(str, Enum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    NOT_AVAILABLE = "NOT_AVAILABLE"


class RegistryMatchStatus(str, Enum):
    EXACT_MATCH = "EXACT_MATCH"
    PARTIAL_MATCH = "PARTIAL_MATCH"
    NOT_FOUND = "NOT_FOUND"
    REVOKED = "REVOKED"
    EXPIRED = "EXPIRED"
    INACTIVE = "INACTIVE"
    FIELD_CONFLICT = "FIELD_CONFLICT"
    UNKNOWN = "UNKNOWN"
    UNAVAILABLE = "UNAVAILABLE"


class ValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or integrity validation."""


@dataclass
class ValidatedImage:
    """In-memory validated upload representation (never persisted to disk by default)."""

    filename: str
    image_format: str
    size_bytes: int
    width: int
    height: int
    rgb_array: np.ndarray  # H x W x 3 uint8 RGB
    exif_rotated: bool = False


@dataclass
class PreprocessResult:
    """Outputs of OpenCV preprocessing, preserving untouched original + working copies."""

    original_rgb: np.ndarray
    card_rgb: np.ndarray  # Perspective-corrected card crop if detected, else oriented original
    ocr_image: np.ndarray  # Resized, contrast-enhanced RGB image for OCR
    card_boundary_detected: bool
    card_quad: list[tuple[int, int]] | None = None
    detected_aspect_ratio: float | None = None
    estimated_skew_degrees: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class OCRDetection:
    """Single text region detected by the OCR engine."""

    text: str
    bbox: list[tuple[float, float]]
    confidence: float


@dataclass
class FieldValue:
    """Single extracted card field with raw value, normalised value, and OCR confidence."""

    raw_value: str | None
    normalized_value: str | None
    confidence: float | None
    is_unknown: bool = False
    reason: str | None = None

    @property
    def display_value(self) -> str:
        if self.is_unknown or not self.raw_value:
            return "UNKNOWN"
        return self.raw_value


@dataclass
class ExtractedFields:
    """Structured fields parsed from OCR detections."""

    student_id: FieldValue
    full_name: FieldValue
    department: FieldValue
    institution: FieldValue
    valid_until: FieldValue
    raw_lines: list[str] = field(default_factory=list)
    mean_confidence: float | None = None
    ocr_available: bool = True
    ocr_error: str | None = None

    def to_summary_dict(self) -> dict[str, dict[str, Any]]:
        mapping = {
            "student_id": self.student_id,
            "name": self.full_name,
            "department": self.department,
            "institution": self.institution,
            "valid_until": self.valid_until,
        }
        return {
            key: {
                "value": fv.display_value,
                "normalized": fv.normalized_value if not fv.is_unknown else None,
                "confidence": round(fv.confidence, 4) if fv.confidence is not None else None,
                "status": "UNKNOWN" if fv.is_unknown else "EXTRACTED",
                "note": fv.reason,
            }
            for key, fv in mapping.items()
        }


@dataclass
class RegistryRecord:
    """Canonical institutional record assembled from Supabase `students` + `issued_ids`."""

    student_id: str
    full_name: str
    department: str
    institution: str
    valid_until: str | None
    status: str  # active, expired, revoked, inactive
    record_type: str  # student, staff
    card_number: str | None = None
    issued_id_uuid: str | None = None
    revocation_reason: str | None = None


@dataclass
class VerificationLogEntry:
    """Privacy-preserving screening audit record stored in Supabase `verification_logs`."""

    id: str
    verified_at: str
    classification: str
    registry_match_status: str
    matched_student_id: str | None
    rule_ids: list[str]
    processing_ms: float | None
    manual_review_required: bool
    manual_reviewed: bool
    reviewer_note: str | None = None


@dataclass
class FieldComparison:
    """Comparison outcome for a single extracted field against the registry."""

    field_name: str
    extracted_value: str
    registry_value: str | None
    status: str  # MATCH, MISMATCH, PARTIAL_MATCH, UNKNOWN, NOT_CHECKED
    confidence: float | None = None
    similarity: float | None = None
    note: str = ""


@dataclass
class RegistryResult:
    """Institutional database verification outcome."""

    match_status: RegistryMatchStatus
    record: RegistryRecord | None = None
    field_comparisons: list[FieldComparison] = field(default_factory=list)
    high_confidence_name_conflict: bool = False
    is_expired_by_date: bool = False
    summary: str = ""
    registry_available: bool = True
    error_message: str | None = None


@dataclass
class CheckResult:
    """Outcome of a single image-quality, geometry, or template check."""

    name: str
    display_name: str
    category: str  # image_quality | geometry | template
    status: CheckStatus
    evidence: str
    metric_value: str | None = None
    limitation: str = (
        "Visual and quality checks are supporting indicators only and never "
        "constitute standalone proof of forgery."
    )


@dataclass
class EvidenceBundle:
    """All structured evidence supplied to the deterministic decision engine."""

    fields: ExtractedFields
    registry: RegistryResult
    checks: list[CheckResult]
    template_configured: bool = False
    institution_approved_strict_rule: bool = False


@dataclass
class DecisionResult:
    """Output of the three-way classification engine."""

    status: ClassificationStatus
    short_explanation: str
    reasons: list[str]
    next_action: str
    rule_ids: list[str]
    risk_score: float | None = None  # Kept null per TRD §6.2


@dataclass
class PipelineStepTrace:
    """Lightweight trace for step-based UI display (no PII logged)."""

    step_number: int
    title: str
    status: str  # DONE | WARNING | ERROR
    detail: str
    elapsed_ms: float


@dataclass
class AnalysisResult:
    """Complete end-to-end analysis result returned to the Streamlit UI."""

    status: ClassificationStatus
    short_explanation: str
    reasons: list[str]
    next_action: str
    rule_ids: list[str]
    fields: ExtractedFields
    registry: RegistryResult
    checks: list[CheckResult]
    detections: list[OCRDetection]
    preprocess: PreprocessResult
    validated: ValidatedImage
    steps: list[PipelineStepTrace] = field(default_factory=list)
    total_elapsed_ms: float = 0.0
    risk_score: float | None = None  # Kept null per TRD §6.2
    verification_log_id: str | None = None

    def to_contract_dict(self) -> dict[str, Any]:
        """Serialize to the structured JSON schema specified in TRD §6.2."""
        return {
            "status": self.status.value,
            "short_explanation": self.short_explanation,
            "reasons": list(self.reasons),
            "next_action": self.next_action,
            "rule_ids": list(self.rule_ids),
            "fields": self.fields.to_summary_dict(),
            "registry": {
                "match": self.registry.match_status.value,
                "record_status": self.registry.record.status if self.registry.record else None,
                "record_type": self.registry.record.record_type if self.registry.record else None,
                "summary": self.registry.summary,
            },
            "checks": [
                {
                    "name": c.name,
                    "display_name": c.display_name,
                    "category": c.category,
                    "status": c.status.value,
                    "evidence": c.evidence,
                    "metric_value": c.metric_value,
                }
                for c in self.checks
            ],
            "risk_score": self.risk_score,
            "verification_log_id": self.verification_log_id,
        }


def dataclass_to_dict(obj: Any) -> Any:
    return asdict(obj)
