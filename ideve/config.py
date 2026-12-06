"""Centralized configuration for IDeve.

All thresholds, file limits, paths, OCR settings, field-extraction patterns,
and decision policy parameters live here—kept strictly separate from business logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SUPABASE_DIR = BASE_DIR / "supabase"
DEFAULT_CSV_PATH = DATA_DIR / "demo_registry.csv"
DEFAULT_TEMPLATE_PATH = DATA_DIR / "card_template.json"
DEFAULT_SAMPLES_DIR = DATA_DIR / "samples"
DEFAULT_OCR_MODEL_DIR = BASE_DIR / ".models" / "easyocr"
DEFAULT_ENV_PATH = BASE_DIR / ".env"
DEFAULT_SCHEMA_SQL_PATH = SUPABASE_DIR / "schema.sql"
DEFAULT_SEED_SQL_PATH = SUPABASE_DIR / "seed.sql"

DISCLAIMER_TEXT = (
    "IDeve is a prototype screening tool. Human verification is required "
    "before making adverse identity or access decisions."
)


@dataclass(frozen=True)
class UploadConfig:
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    allowed_formats: tuple[str, ...] = ("JPEG", "PNG")
    max_file_size_bytes: int = 10 * 1024 * 1024  # 10 MB default
    # Hard minimum to reject corrupt/icon images at upload; low-res cards
    # between hard_min and recommended_min are flagged as low resolution in checks.
    hard_min_dimension_px: int = 120
    recommended_min_dimension_px: int = 300


@dataclass(frozen=True)
class PreprocessConfig:
    target_max_width: int = 1400
    target_min_width: int = 900
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    denoise_diameter: int = 3
    denoise_sigma_color: float = 20.0
    denoise_sigma_space: float = 20.0
    # Card boundary detection tolerances
    min_card_area_ratio: float = 0.25
    max_card_area_ratio: float = 0.98
    card_aspect_min: float = 1.15
    card_aspect_max: float = 2.10


@dataclass(frozen=True)
class OCRConfig:
    languages: tuple[str, ...] = ("en",)
    use_gpu: bool = False
    min_field_confidence: float = 0.60
    high_confidence_threshold: float = 0.72
    line_y_tolerance_ratio: float = 0.55
    model_storage_dir: Path = DEFAULT_OCR_MODEL_DIR


@dataclass(frozen=True)
class ImageCheckConfig:
    # Laplacian variance blur thresholds
    blur_fail_threshold: float = 35.0
    blur_warn_threshold: float = 95.0
    # Resolution thresholds (shorter side in pixels)
    min_resolution_fail_px: int = 240
    min_resolution_warn_px: int = 360
    # Glare / overexposure thresholds (fraction of pixels with luminance >= 248)
    glare_intensity_threshold: int = 248
    glare_warn_ratio: float = 0.14
    glare_fail_ratio: float = 0.30
    # Skew thresholds (degrees)
    skew_warn_degrees: float = 4.0
    skew_fail_degrees: float = 12.0
    # Expected standard ID-1 card aspect ratio (~85.6mm x 54mm = 1.586)
    expected_aspect_ratio: float = 1.586
    aspect_ratio_warn_tolerance: float = 0.25
    # Edge clipping / cropping heuristic
    border_edge_clip_threshold: float = 0.12


@dataclass(frozen=True)
class DecisionConfig:
    # Minimum OCR confidence on ID and Name to assert an authoritative contradiction
    authoritative_confidence_threshold: float = 0.65
    # Minimum OCR confidence to accept fields for GENUINE screening
    required_field_confidence: float = 0.60
    # Name similarity bounds (difflib SequenceMatcher ratio):
    # >= exact_fuzzy_warn_threshold treated as potential OCR typo -> SUSPICIOUS (manual check)
    # < contradiction_similarity_ceiling treated as clear different person -> FAKE (when confidence is high)
    name_ocr_typo_threshold: float = 0.80
    name_contradiction_ceiling: float = 0.75
    # Institution-approved multi-indicator rule (disabled by default per TRD §7.5 rule 4)
    enable_approved_multi_indicator_fake_rule: bool = False
    min_independent_strong_indicators_for_fake: int = 3


@dataclass(frozen=True)
class FieldPatternConfig:
    """Configurable patterns and labels for campus ID card field extraction."""

    id_labels: tuple[str, ...] = (
        "id no",
        "id number",
        "student id",
        "staff id",
        "emp id",
        "employee id",
        "roll no",
        "reg no",
        "id:",
        "id",
    )
    name_labels: tuple[str, ...] = (
        "full name",
        "student name",
        "staff name",
        "holder name",
        "name",
    )
    department_labels: tuple[str, ...] = (
        "department",
        "dept",
        "programme",
        "program",
        "branch",
        "faculty",
        "division",
    )
    institution_labels: tuple[str, ...] = (
        "institution",
        "institute",
        "university",
        "college",
        "academy",
        "school of",
    )
    valid_until_labels: tuple[str, ...] = (
        "valid until",
        "valid thru",
        "valid up to",
        "valid upto",
        "valid till",
        "expires",
        "expiry",
        "exp date",
        "validity",
    )
    # Regex patterns matching common campus ID formats (preserving leading zeros)
    id_regex_patterns: tuple[str, ...] = (
        r"\b(?:STU|STF|IDV|EMP|FAC|REG)[-\s]?[A-Z0-9]{2,6}(?:-[A-Z0-9]{2,6})?\b",
        r"\b0\d{3,7}\b",
    )
    date_regex_patterns: tuple[str, ...] = (
        r"\b\d{4}[-/]\d{2}[-/]\d{2}\b",
        r"\b\d{2}[-/]\d{2}[-/]\d{4}\b",
        r"\b(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s+\d{4}\b",
        r"\b\d{2}/\d{4}\b",
    )


@dataclass(frozen=True)
class SupabaseConfig:
    """Supabase PostgreSQL table names and configuration paths.

    Credentials are NEVER stored here; they are loaded exclusively from
    backend environment variables (.env) by ideve.supabase_client.
    """

    env_path: Path = DEFAULT_ENV_PATH
    schema_sql_path: Path = DEFAULT_SCHEMA_SQL_PATH
    seed_sql_path: Path = DEFAULT_SEED_SQL_PATH
    students_table: str = "students"
    issued_ids_table: str = "issued_ids"
    verification_logs_table: str = "verification_logs"


@dataclass(frozen=True)
class AppConfig:
    upload: UploadConfig = field(default_factory=UploadConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    image_checks: ImageCheckConfig = field(default_factory=ImageCheckConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    field_patterns: FieldPatternConfig = field(default_factory=FieldPatternConfig)
    supabase: SupabaseConfig = field(default_factory=SupabaseConfig)
    default_csv_path: Path = DEFAULT_CSV_PATH
    default_template_path: Path = DEFAULT_TEMPLATE_PATH
    default_samples_dir: Path = DEFAULT_SAMPLES_DIR


DEFAULT_CONFIG = AppConfig()
