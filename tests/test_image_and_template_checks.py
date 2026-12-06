"""Unit tests for OpenCV image-quality checks and reference template checks."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ideve.config import DEFAULT_CONFIG
from ideve.image_checks import run_image_checks
from ideve.image_preprocess import preprocess_image
from ideve.schemas import CheckStatus
from ideve.template_checks import load_template_config


def test_clean_demo_card_passes_all_checks() -> None:
    sample_path = DEFAULT_CONFIG.default_samples_dir / "genuine_STU001.png"
    assert sample_path.exists()
    rgb = np.asarray(Image.open(sample_path).convert("RGB"))
    pre = preprocess_image(rgb)
    tpl = load_template_config()

    checks = run_image_checks(pre, template_config=tpl)
    status_by_name = {c.name: c.status for c in checks}

    assert status_by_name["blur_sharpness"] == CheckStatus.PASS
    assert status_by_name["resolution"] == CheckStatus.PASS
    assert status_by_name["glare_overexposure"] == CheckStatus.PASS
    assert status_by_name["card_boundary_aspect"] == CheckStatus.PASS
    assert status_by_name["skew_and_cropping"] == CheckStatus.PASS
    assert status_by_name["reference_template"] == CheckStatus.PASS


def test_blurry_glare_card_triggers_quality_flags() -> None:
    sample_path = DEFAULT_CONFIG.default_samples_dir / "suspicious_blurry_STU001.png"
    assert sample_path.exists()
    rgb = np.asarray(Image.open(sample_path).convert("RGB"))
    pre = preprocess_image(rgb)

    checks = run_image_checks(pre, template_config=load_template_config())
    status_by_name = {c.name: c.status for c in checks}

    assert status_by_name["blur_sharpness"] in (CheckStatus.WARNING, CheckStatus.FAIL)


def test_missing_template_returns_not_available_and_mismatched_header_warns() -> None:
    sample_path = DEFAULT_CONFIG.default_samples_dir / "genuine_STU001.png"
    rgb = np.asarray(Image.open(sample_path).convert("RGB"))
    pre = preprocess_image(rgb)

    checks_no_tpl = run_image_checks(pre, template_config=None)
    tpl_chk = next(c for c in checks_no_tpl if c.name == "reference_template")
    assert tpl_chk.status == CheckStatus.NOT_AVAILABLE

    # Alter header to bright green so it deviates from template navy
    altered = rgb.copy()
    altered[:140, :, :] = (40, 190, 80)
    checks_alt = run_image_checks(preprocess_image(altered), template_config=load_template_config())
    tpl_alt = next(c for c in checks_alt if c.name == "reference_template")
    assert tpl_alt.status == CheckStatus.WARNING
