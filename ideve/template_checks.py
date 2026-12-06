"""Optional reference card-template layout checks for IDeve.

Per PRD/TRD, template deviations act as supporting warnings unless an explicitly
validated institutional rule is configured. They never trigger FAKE alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ideve.config import DEFAULT_CONFIG
from ideve.schemas import CheckResult, CheckStatus


def load_template_config(path: Path | str | None = None) -> dict[str, Any] | None:
    """Load JSON reference template specification if available."""
    target = Path(path) if path is not None else DEFAULT_CONFIG.default_template_path
    if not target.exists():
        return None
    try:
        with target.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _crop_normalized(rgb: np.ndarray, region: dict[str, Any]) -> np.ndarray:
    h, w = rgb.shape[:2]
    x1 = max(0, min(w - 1, int(round(region["x_min"] * w))))
    y1 = max(0, min(h - 1, int(round(region["y_min"] * h))))
    x2 = max(x1 + 1, min(w, int(round(region["x_max"] * w))))
    y2 = max(y1 + 1, min(h, int(round(region["y_max"] * h))))
    return rgb[y1:y2, x1:x2]


def run_template_checks(
    card_rgb: np.ndarray,
    template_config: dict[str, Any] | None = None,
) -> list[CheckResult]:
    """Compare card layout anchors against a configured campus template."""
    if not template_config:
        return [
            CheckResult(
                name="reference_template",
                display_name="Reference Template Comparison",
                category="template",
                status=CheckStatus.NOT_AVAILABLE,
                evidence="No reference card template configured for comparison.",
                metric_value="Not configured",
            )
        ]

    h, w = card_rgb.shape[:2]
    if h < 40 or w < 40:
        return [
            CheckResult(
                name="reference_template",
                display_name="Reference Template Comparison",
                category="template",
                status=CheckStatus.NOT_AVAILABLE,
                evidence="Card image dimensions are too small to run template checks.",
            )
        ]

    template_name = template_config.get("template_name", "Configured template")
    findings_ok: list[str] = []
    findings_warn: list[str] = []

    # 1. Aspect ratio against template
    expected_ar = float(template_config.get("expected_aspect_ratio", 1.586))
    ar_tol = float(template_config.get("aspect_ratio_tolerance", 0.22))
    actual_ar = w / float(h)
    if abs(actual_ar - expected_ar) <= ar_tol:
        findings_ok.append(f"aspect ratio {actual_ar:.2f} matches {expected_ar:.2f}")
    else:
        findings_warn.append(
            f"aspect ratio {actual_ar:.2f} deviates from template {expected_ar:.2f} (±{ar_tol:.2f})"
        )

    # 2. Header color banner check
    header_cfg = template_config.get("header_region")
    if isinstance(header_cfg, dict) and "expected_rgb" in header_cfg:
        header_crop = _crop_normalized(card_rgb, header_cfg)
        mean_rgb = header_crop.reshape(-1, 3).mean(axis=0)
        expected_rgb = np.array(header_cfg["expected_rgb"], dtype=np.float32)
        color_dist = float(np.linalg.norm(mean_rgb - expected_rgb))
        tol = float(header_cfg.get("color_distance_tolerance", 85.0))
        if color_dist <= tol:
            findings_ok.append(f"header band color consistent (Δ={color_dist:.1f})")
        else:
            findings_warn.append(
                f"header color differs from configured template (Δ={color_dist:.1f} > {tol:.0f})"
            )

    # 3. Portrait box presence check (visual structure/variance, not biometric)
    portrait_cfg = template_config.get("portrait_region")
    if isinstance(portrait_cfg, dict):
        portrait_crop = _crop_normalized(card_rgb, portrait_cfg)
        gray_p = cv2.cvtColor(portrait_crop, cv2.COLOR_RGB2GRAY)
        edges_p = cv2.Canny(gray_p, 50, 140)
        edge_density = float(np.count_nonzero(edges_p)) / float(max(edges_p.size, 1))
        color_std = float(portrait_crop.std())
        min_edge = float(portrait_cfg.get("min_edge_density", 0.015))
        min_std = float(portrait_cfg.get("min_color_std", 12.0))
        if edge_density >= min_edge and color_std >= min_std:
            findings_ok.append("portrait box region populated")
        else:
            findings_warn.append("expected portrait box region appears blank or low-detail")

    # 4. Text region contrast presence
    text_cfg = template_config.get("text_region")
    if isinstance(text_cfg, dict):
        text_crop = _crop_normalized(card_rgb, text_cfg)
        gray_t = cv2.cvtColor(text_crop, cv2.COLOR_RGB2GRAY)
        contrast_std = float(gray_t.std())
        min_contrast = float(text_cfg.get("min_contrast_std", 18.0))
        if contrast_std >= min_contrast:
            findings_ok.append("text field zone has readable contrast")
        else:
            findings_warn.append("text field zone shows unusually low contrast")

    # 5. Logo region visual activity
    logo_cfg = template_config.get("logo_region")
    if isinstance(logo_cfg, dict):
        logo_crop = _crop_normalized(card_rgb, logo_cfg)
        logo_std = float(logo_crop.std())
        min_logo_std = float(logo_cfg.get("min_color_std", 15.0))
        if logo_std >= min_logo_std:
            findings_ok.append("logo anchor region present")
        else:
            findings_warn.append("expected logo anchor region shows minimal detail")

    total_checks = len(findings_ok) + len(findings_warn)
    passed_count = len(findings_ok)

    if not findings_warn:
        status = CheckStatus.PASS
        evidence = (
            f"Layout aligns with {template_name} ({passed_count}/{total_checks} anchors matched: "
            + "; ".join(findings_ok)
            + ")."
        )
    else:
        # Template mismatches are warnings only, never proof of forgery on their own.
        status = CheckStatus.WARNING
        evidence = (
            f"Partial deviation from {template_name} ({passed_count}/{total_checks} anchors matched). "
            "Deviations: "
            + "; ".join(findings_warn)
            + "."
        )

    return [
        CheckResult(
            name="reference_template",
            display_name="Reference Template Alignment",
            category="template",
            status=status,
            evidence=evidence,
            metric_value=f"{passed_count}/{total_checks} anchors",
            limitation=(
                "Template checks verify basic layout geometry and region cues for one configured "
                "card design; different card versions or lighting can trigger warnings without "
                "indicating forgery."
            ),
        )
    ]
