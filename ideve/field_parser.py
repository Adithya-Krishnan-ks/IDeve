"""Field extraction and text normalisation for campus ID cards.

Maps EasyOCR detections into structured fields (student_id, full_name,
department, institution, valid_until). Uncertain or missing fields are marked
UNKNOWN instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

from ideve.config import DEFAULT_CONFIG, FieldPatternConfig, OCRConfig
from ideve.schemas import ExtractedFields, FieldValue, OCRDetection

_MONTH_MAP = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


def normalize_whitespace(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned if cleaned else None


def normalize_id(raw: str | None) -> str | None:
    """Normalise ID numbers while preserving leading zeros and meaningful characters.

    Also corrects common OCR digit-vs-letter confusion (O->0, I/L->1) strictly
    within the numeric suffix of recognised campus ID prefixes (e.g. STUOO1 -> STU001).
    """
    cleaned = normalize_whitespace(raw)
    if not cleaned:
        return None
    upper = cleaned.upper()
    # Remove stray punctuation at boundaries (e.g. colons or brackets)
    upper = upper.strip(":;.,#|[]()")
    # Remove spaces directly adjacent to hyphens: "IDV - 2026 - 001" -> "IDV-2026-001"
    upper = re.sub(r"\s*-\s*", "-", upper)
    # Collapse single space between standard 3-letter campus prefix and suffix
    upper = re.sub(r"\b(STU|STF|EMP|FAC|REG)\s+([0-9OIL]{2,8})\b", r"\1\2", upper)

    # Fix O/I/L confusion strictly inside numeric suffixes of known campus prefixes
    m_pref = re.fullmatch(r"(STU|STF|EMP|FAC|REG)(-?)([0-9OIL]{2,8})", upper)
    if m_pref and any(ch.isdigit() for ch in m_pref.group(3)):
        fixed_digits = m_pref.group(3).translate(str.maketrans({"O": "0", "I": "1", "L": "1"}))
        upper = f"{m_pref.group(1)}{m_pref.group(2)}{fixed_digits}"

    m_hyph = re.fullmatch(r"(IDV|STU|STF|EMP|FAC|REG)-([0-9OIL]{4})-([0-9OIL]{2,6})", upper)
    if m_hyph:
        trans = str.maketrans({"O": "0", "I": "1", "L": "1"})
        upper = f"{m_hyph.group(1)}-{m_hyph.group(2).translate(trans)}-{m_hyph.group(3).translate(trans)}"

    return upper if upper else None


def normalize_name(raw: str | None) -> str | None:
    """Normalise person name for case/whitespace-insensitive matching."""
    cleaned = normalize_whitespace(raw)
    if not cleaned:
        return None
    # Strip edge punctuation; turn periods/commas into spaces then collapse
    cleaned = re.sub(r"[.,;:]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().casefold()
    return cleaned if cleaned else None


def normalize_text(raw: str | None) -> str | None:
    """Normalise general text fields (department, institution)."""
    cleaned = normalize_whitespace(raw)
    if not cleaned:
        return None
    cleaned = re.sub(r"[:;|]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().casefold()
    return cleaned if cleaned else None


def normalize_date(raw: str | None) -> str | None:
    """Attempt to normalise common ID validity dates to ISO YYYY-MM-DD."""
    cleaned = normalize_whitespace(raw)
    if not cleaned:
        return None
    candidate = cleaned.strip(":;., ")

    # ISO YYYY-MM-DD or YYYY/MM/DD
    m_iso = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", candidate)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            pass

    # DD-MM-YYYY or DD/MM/YYYY
    m_dmy = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b", candidate)
    if m_dmy:
        d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            pass

    # MMM YYYY (e.g. "AUG 2027" -> last safe day or YYYY-MM)
    m_my = re.search(
        r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s+(\d{4})\b",
        candidate.upper(),
    )
    if m_my:
        mo = _MONTH_MAP[m_my.group(1)]
        y = int(m_my.group(2))
        return f"{y:04d}-{mo:02d}"

    # MM/YYYY
    m_slash = re.search(r"\b(\d{2})/(\d{4})\b", candidate)
    if m_slash:
        mo, y = int(m_slash.group(1)), int(m_slash.group(2))
        if 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}"

    return candidate


@dataclass
class _OCRLine:
    tokens: list[OCRDetection]
    y_center: float
    x_min: float

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self.tokens).strip()

    @property
    def confidence(self) -> float:
        if not self.tokens:
            return 0.0
        return float(sum(t.confidence for t in self.tokens) / len(self.tokens))


def _bbox_metrics(bbox: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Return (x_min, y_center, height) for a 4-point polygon bbox."""
    if not bbox:
        return 0.0, 0.0, 20.0
    xs = [pt[0] for pt in bbox]
    ys = [pt[1] for pt in bbox]
    x_min = min(xs)
    y_min, y_max = min(ys), max(ys)
    return x_min, (y_min + y_max) / 2.0, max(y_max - y_min, 8.0)


def _group_detections_into_lines(
    detections: Sequence[OCRDetection],
    y_tolerance_ratio: float = 0.55,
) -> list[_OCRLine]:
    """Group bounding-box OCR detections into reading-order horizontal lines."""
    if not detections:
        return []

    enriched = []
    for det in detections:
        x_min, y_c, h = _bbox_metrics(det.bbox)
        enriched.append((y_c, x_min, h, det))

    enriched.sort(key=lambda item: (item[0], item[1]))

    lines: list[list[tuple[float, float, float, OCRDetection]]] = []
    for item in enriched:
        y_c, _, h, _ = item
        placed = False
        for group in lines:
            mean_y = sum(g[0] for g in group) / len(group)
            mean_h = sum(g[2] for g in group) / len(group)
            tol = max(mean_h, h) * y_tolerance_ratio
            if abs(y_c - mean_y) <= tol:
                group.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])

    result: list[_OCRLine] = []
    for group in lines:
        group.sort(key=lambda g: g[1])  # left-to-right within each line
        tokens = [g[3] for g in group]
        mean_y = sum(g[0] for g in group) / len(group)
        min_x = min(g[1] for g in group)
        result.append(_OCRLine(tokens=tokens, y_center=mean_y, x_min=min_x))

    result.sort(key=lambda ln: ln.y_center)
    return result


def _make_field(
    raw_value: str | None,
    confidence: float | None,
    normalizer,
    min_confidence: float,
    missing_reason: str = "Field not detected in OCR output.",
) -> FieldValue:
    """Create a FieldValue enforcing the confidence threshold -> UNKNOWN rule."""
    cleaned = normalize_whitespace(raw_value)
    if not cleaned:
        return FieldValue(
            raw_value=None,
            normalized_value=None,
            confidence=confidence,
            is_unknown=True,
            reason=missing_reason,
        )

    norm = normalizer(cleaned)
    if confidence is not None and confidence < min_confidence:
        return FieldValue(
            raw_value=cleaned,
            normalized_value=norm,
            confidence=confidence,
            is_unknown=True,
            reason=(
                f"OCR confidence ({confidence:.2f}) is below configured threshold "
                f"({min_confidence:.2f}); marked UNKNOWN to avoid guessing."
            ),
        )

    return FieldValue(
        raw_value=cleaned,
        normalized_value=norm,
        confidence=confidence,
        is_unknown=False,
        reason=None,
    )


def _extract_labeled_value(
    lines: list[_OCRLine],
    labels: Sequence[str],
) -> tuple[str | None, float | None, int | None]:
    """Find a field value appearing after a label on the same line or the next line.

    Returns (extracted_value, value_confidence, matched_line_index).
    """
    # Sort labels longest-first so "student id" / "id no" match before "id"
    sorted_labels = sorted(labels, key=len, reverse=True)

    for idx, line in enumerate(lines):
        full_text = line.text

        for label in sorted_labels:
            clean_lbl = label.rstrip(":").strip()
            # Match whole label phrase only (must NOT match prefix of another word like "ID" inside "IDENTITY")
            pattern = rf"(?:^|\b){re.escape(clean_lbl)}(?!\w)\s*[:\-]?\s*(.*)$"
            match = re.search(pattern, full_text, flags=re.IGNORECASE)
            if not match:
                continue

            # Guard against matching a substring inside another word like "valid" matching "id"
            start_pos = match.start()
            if start_pos > 0 and full_text[start_pos - 1].isalnum():
                continue

            remainder = match.group(1).strip(" :|-")
            if remainder:
                # Prefer confidence of tokens belonging to the value portion, not the label token
                val_confs = [
                    t.confidence
                    for t in line.tokens
                    if t.text.strip(" :|-").casefold() not in {lbl.strip(":") for lbl in sorted_labels}
                    and (
                        t.text.strip().casefold() in remainder.casefold()
                        or remainder.casefold() in t.text.strip().casefold()
                    )
                ]
                conf = (
                    sum(val_confs) / len(val_confs)
                    if val_confs
                    else line.confidence
                )
                return remainder, float(conf), idx

            # Value might sit on the very next line (label-above-value layout)
            if idx + 1 < len(lines):
                next_line = lines[idx + 1]
                next_lower = next_line.text.casefold().strip(" :")
                if next_lower and not next_lower.endswith(":"):
                    return next_line.text.strip(" :|-"), float(next_line.confidence), idx + 1

    return None, None, None


def _extract_id_fallback(
    lines: list[_OCRLine],
    patterns: Sequence[str],
) -> tuple[str | None, float | None]:
    """Fallback regex extraction for institutional IDs when label OCR is obscured."""
    best: tuple[str, float] | None = None
    for line in lines:
        for token in line.tokens:
            for pat in patterns:
                m = re.search(pat, token.text, flags=re.IGNORECASE)
                if m:
                    candidate = m.group(0).strip()
                    if best is None or token.confidence > best[1]:
                        best = (candidate, float(token.confidence))
        for pat in patterns:
            m = re.search(pat, line.text, flags=re.IGNORECASE)
            if m:
                candidate = m.group(0).strip()
                if best is None or line.confidence > best[1]:
                    best = (candidate, float(line.confidence))
    if best:
        return best[0], best[1]
    return None, None


def _extract_date_fallback(
    lines: list[_OCRLine],
    patterns: Sequence[str],
) -> tuple[str | None, float | None]:
    for line in lines:
        for pat in patterns:
            m = re.search(pat, line.text, flags=re.IGNORECASE)
            if m:
                return m.group(0).strip(), float(line.confidence)
    return None, None


def _extract_institution(
    lines: list[_OCRLine],
    labels: Sequence[str],
) -> tuple[str | None, float | None]:
    """Extract institution name from either a labeled line or a header line containing institution keywords."""
    # First check explicit "Institution: ..." label
    val, conf, _ = _extract_labeled_value(lines, ("institution",))
    if val:
        return val, conf

    # Otherwise look in top lines for university/institute/college header text
    header_keywords = ("institute", "university", "college", "academy", "polytechnic", "school")
    for line in lines[:4]:
        lower = line.text.casefold()
        if any(kw in lower for kw in header_keywords):
            # Ignore generic subtitle lines like "STUDENT IDENTITY CARD"
            if "identity card" in lower and not any(
                kw in lower.replace("identity card", "") for kw in header_keywords
            ):
                continue
            return line.text.strip(), float(line.confidence)

    _ = labels
    return None, None


def extract_fields(
    detections: Sequence[OCRDetection],
    field_config: FieldPatternConfig | None = None,
    ocr_config: OCRConfig | None = None,
) -> ExtractedFields:
    """Parse OCR detections into structured, normalised campus ID fields."""
    f_cfg = field_config or DEFAULT_CONFIG.field_patterns
    o_cfg = ocr_config or DEFAULT_CONFIG.ocr
    min_conf = o_cfg.min_field_confidence

    if not detections:
        empty = FieldValue(
            raw_value=None,
            normalized_value=None,
            confidence=None,
            is_unknown=True,
            reason="No readable text detected by OCR.",
        )
        return ExtractedFields(
            student_id=empty,
            full_name=empty,
            department=empty,
            institution=empty,
            valid_until=empty,
            raw_lines=[],
            mean_confidence=None,
            ocr_available=True,
        )

    lines = _group_detections_into_lines(detections, o_cfg.line_y_tolerance_ratio)
    raw_lines = [ln.text for ln in lines]
    mean_conf = float(sum(d.confidence for d in detections) / len(detections))

    # 1. Student / Staff ID
    id_raw, id_conf, _ = _extract_labeled_value(lines, f_cfg.id_labels)
    if id_raw:
        # If the line also captured trailing text after the ID, prefer regex match inside it
        for pat in f_cfg.id_regex_patterns:
            m = re.search(pat, id_raw, flags=re.IGNORECASE)
            if m:
                id_raw = m.group(0).strip()
                break
        else:
            # Take first non-empty whitespace-delimited ID token if multiple unrelated words exist
            tokens = id_raw.split()
            if len(tokens) > 1 and any(ch.isdigit() for ch in tokens[0]):
                id_raw = tokens[0]
    else:
        id_raw, id_conf = _extract_id_fallback(lines, f_cfg.id_regex_patterns)

    student_id = _make_field(
        id_raw,
        id_conf,
        normalize_id,
        min_conf,
        missing_reason="ID number could not be located on the card.",
    )

    # 2. Full Name
    name_raw, name_conf, _ = _extract_labeled_value(lines, f_cfg.name_labels)
    full_name = _make_field(
        name_raw,
        name_conf,
        normalize_name,
        min_conf,
        missing_reason="Cardholder name could not be located on the card.",
    )

    # 3. Department / Programme
    dept_raw, dept_conf, _ = _extract_labeled_value(lines, f_cfg.department_labels)
    department = _make_field(
        dept_raw,
        dept_conf,
        normalize_text,
        min_conf,
        missing_reason="Department / programme not detected on the card.",
    )

    # 4. Institution
    inst_raw, inst_conf = _extract_institution(lines, f_cfg.institution_labels)
    institution = _make_field(
        inst_raw,
        inst_conf,
        normalize_text,
        min_conf,
        missing_reason="Institution name not detected on the card.",
    )

    # 5. Validity / Expiry Date
    date_raw, date_conf, _ = _extract_labeled_value(lines, f_cfg.valid_until_labels)
    if date_raw:
        for pat in f_cfg.date_regex_patterns:
            m = re.search(pat, date_raw, flags=re.IGNORECASE)
            if m:
                date_raw = m.group(0).strip()
                break
    else:
        date_raw, date_conf = _extract_date_fallback(lines, f_cfg.date_regex_patterns)

    valid_until = _make_field(
        date_raw,
        date_conf,
        normalize_date,
        min_conf,
        missing_reason="Validity / expiry date not detected on the card.",
    )

    return ExtractedFields(
        student_id=student_id,
        full_name=full_name,
        department=department,
        institution=institution,
        valid_until=valid_until,
        raw_lines=raw_lines,
        mean_confidence=round(mean_conf, 4),
        ocr_available=True,
    )
