"""Unit tests for text normalisation and OCR field extraction."""

from __future__ import annotations

from ideve.field_parser import (
    extract_fields,
    normalize_date,
    normalize_id,
    normalize_name,
    normalize_text,
)
from ideve.schemas import OCRDetection


def _det(text: str, x1: float, y1: float, x2: float, y2: float, conf: float = 0.95) -> OCRDetection:
    return OCRDetection(
        text=text,
        bbox=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
        confidence=conf,
    )


def test_normalize_id_preserves_leading_zeros() -> None:
    assert normalize_id("  00412 ") == "00412"
    assert normalize_id("stu 001") == "STU001"
    assert normalize_id("STUOO1") == "STU001"
    assert normalize_id("idv - 2026 - 001") == "IDV-2026-001"
    assert normalize_id("  ") is None


def test_normalize_name_and_text() -> None:
    assert normalize_name("  Dr. Ananya   Menon ") == "dr ananya menon"
    assert normalize_text(" Information  Technology ") == "information technology"


def test_normalize_date_formats() -> None:
    assert normalize_date("2027-08-31") == "2027-08-31"
    assert normalize_date("31/08/2027") == "2027-08-31"
    assert normalize_date("AUG 2027") == "2027-08"
    assert normalize_date("08/2027") == "2027-08"


def test_extract_fields_clear_card() -> None:
    detections = [
        _det("CRESTVIEW INSTITUTE OF TECHNOLOGY", 150, 30, 820, 70, 0.96),
        _det("ID No:", 350, 200, 440, 235, 0.92),
        _det("STU001", 510, 200, 650, 235, 0.95),
        _det("Name:", 350, 280, 440, 315, 0.91),
        _det("Aarav Menon", 510, 280, 740, 315, 0.94),
        _det("Department:", 350, 360, 490, 395, 0.90),
        _det("Information Technology", 510, 360, 820, 395, 0.89),
        _det("Valid Until:", 350, 440, 480, 475, 0.91),
        _det("2027-08-31", 510, 440, 680, 475, 0.93),
    ]
    fields = extract_fields(detections)
    assert not fields.student_id.is_unknown
    assert fields.student_id.normalized_value == "STU001"
    assert fields.full_name.normalized_value == "aarav menon"
    assert fields.department.normalized_value == "information technology"
    assert fields.institution.normalized_value == "crestview institute of technology"
    assert fields.valid_until.normalized_value == "2027-08-31"


def test_extract_fields_marks_low_confidence_and_missing_unknown() -> None:
    detections = [
        _det("ID No:", 350, 200, 440, 235, 0.90),
        _det("STU001", 510, 200, 650, 235, 0.42),  # Below 0.60 threshold
        _det("Name:", 350, 280, 440, 315, 0.90),
        _det("Aarav Menon", 510, 280, 740, 315, 0.91),
    ]
    fields = extract_fields(detections)
    assert fields.student_id.is_unknown is True
    assert fields.student_id.display_value == "UNKNOWN"
    assert fields.full_name.is_unknown is False
    assert fields.department.is_unknown is True
    assert fields.valid_until.is_unknown is True
