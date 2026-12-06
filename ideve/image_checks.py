"""Practical OpenCV image-quality and geometry checks for IDeve.

Implements blur detection, resolution assessment, glare/overexposure detection,
card boundary & aspect-ratio checks, skew & cropping checks, and optional
reference-template comparison.

Important policy: Visual anomalies are supporting indicators, never standalone
proof of forgery.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ideve.config import DEFAULT_CONFIG, ImageCheckConfig
from ideve.schemas import CheckResult, CheckStatus, PreprocessResult
from ideve.template_checks import run_template_checks


def _check_blur(card_rgb: np.ndarray, cfg: ImageCheckConfig) -> CheckResult:
    """Assess sharpness using Laplacian variance on a width-normalized grayscale copy."""
    gray = cv2.cvtColor(card_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    # Normalize width to 1000px so sharpness metric is comparable across resolutions.
    if w != 1000:
        scale = 1000.0 / float(max(w, 1))
        gray_norm = cv2.resize(
            gray,
            (1000, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        )
    else:
        gray_norm = gray

    lap_var = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())

    if lap_var < cfg.blur_fail_threshold:
        status = CheckStatus.FAIL
        evidence = (
            f"Image appears heavily blurred (Laplacian variance {lap_var:.1f} < {cfg.blur_fail_threshold:.0f}). "
            "Fine text and visual details may be unreliable."
        )
    elif lap_var < cfg.blur_warn_threshold:
        status = CheckStatus.WARNING
        evidence = (
            f"Moderate blur or softness detected (Laplacian variance {lap_var:.1f}). "
            "Consider capturing a sharper image."
        )
    else:
        status = CheckStatus.PASS
        evidence = f"Image sharpness is adequate for inspection (Laplacian variance {lap_var:.1f})."

    return CheckResult(
        name="blur_sharpness",
        display_name="Blur & Sharpness",
        category="image_quality",
        status=status,
        evidence=evidence,
        metric_value=f"{lap_var:.1f} LapVar",
    )


def _check_resolution(original_rgb: np.ndarray, cfg: ImageCheckConfig) -> CheckResult:
    """Assess whether original uploaded resolution is sufficient for OCR and review."""
    h, w = original_rgb.shape[:2]
    short_side = min(h, w)
    metric = f"{w}×{h} px"

    if short_side < cfg.min_resolution_fail_px:
        status = CheckStatus.FAIL
        evidence = (
            f"Low image resolution ({metric}; shorter side {short_side}px < {cfg.min_resolution_fail_px}px). "
            "Text extraction may miss characters."
        )
    elif short_side < cfg.min_resolution_warn_px:
        status = CheckStatus.WARNING
        evidence = (
            f"Marginal image resolution ({metric}; recommended shorter side >= {cfg.min_resolution_warn_px}px)."
        )
    else:
        status = CheckStatus.PASS
        evidence = f"Image resolution ({metric}) meets screening requirements."

    return CheckResult(
        name="resolution",
        display_name="Resolution Assessment",
        category="image_quality",
        status=status,
        evidence=evidence,
        metric_value=metric,
    )


def _check_glare(card_rgb: np.ndarray, cfg: ImageCheckConfig) -> CheckResult:
    """Detect specular glare / clipped overexposure while respecting clean off-white card stock."""
    # Check pure clipped specular pixels (all channels >= glare_intensity_threshold)
    clipped_mask = np.all(card_rgb >= cfg.glare_intensity_threshold, axis=2)
    clipped_ratio = float(np.mean(clipped_mask))

    gray = cv2.cvtColor(card_rgb, cv2.COLOR_RGB2GRAY)
    mean_lum = float(gray.mean())
    lum_std = float(gray.std())
    washed_out = mean_lum > 235.0 and lum_std < 28.0

    # Also check header/top 24% band for bright blown-out glare spots
    top_band = clipped_mask[: max(1, int(card_rgb.shape[0] * 0.24)), :]
    header_glare_ratio = float(np.mean(top_band))

    effective_ratio = max(clipped_ratio, header_glare_ratio * 0.85)

    if washed_out or effective_ratio >= cfg.glare_fail_ratio:
        status = CheckStatus.FAIL
        evidence = (
            f"Strong glare or overexposure detected ({clipped_ratio * 100:.1f}% clipped bright pixels). "
            "Reflected light may obscure printed card fields."
        )
    elif effective_ratio >= cfg.glare_warn_ratio:
        status = CheckStatus.WARNING
        evidence = (
            f"Noticeable bright reflections/overexposure ({clipped_ratio * 100:.1f}% clipped pixels). "
            "Verify affected areas visually."
        )
    else:
        status = CheckStatus.PASS
        evidence = (
            f"Lighting and exposure are balanced ({clipped_ratio * 100:.1f}% clipped pixels)."
        )

    return CheckResult(
        name="glare_overexposure",
        display_name="Glare & Overexposure",
        category="image_quality",
        status=status,
        evidence=evidence,
        metric_value=f"{clipped_ratio * 100:.1f}% clipped",
    )


def _check_boundary_and_aspect(
    preprocess: PreprocessResult | None,
    card_rgb: np.ndarray,
    cfg: ImageCheckConfig,
) -> CheckResult:
    """Evaluate card boundary detection and aspect ratio consistency."""
    h, w = card_rgb.shape[:2]
    aspect = (
        preprocess.detected_aspect_ratio
        if preprocess and preprocess.detected_aspect_ratio
        else (w / float(max(h, 1)))
    )
    boundary_found = preprocess.card_boundary_detected if preprocess else False
    deviation = abs(aspect - cfg.expected_aspect_ratio)

    if deviation > cfg.aspect_ratio_warn_tolerance:
        status = CheckStatus.WARNING
        evidence = (
            f"Card aspect ratio ({aspect:.2f}) differs from standard ID-1 card proportions "
            f"({cfg.expected_aspect_ratio:.2f} ± {cfg.aspect_ratio_warn_tolerance:.2f}). "
            "Card may be cropped, angled, or use a non-standard format."
        )
    elif boundary_found:
        status = CheckStatus.PASS
        evidence = (
            f"Card boundary isolated with standard proportions (aspect ratio {aspect:.2f})."
        )
    else:
        status = CheckStatus.PASS
        evidence = (
            f"Full-frame card dimensions match standard ID proportions (aspect ratio {aspect:.2f}); "
            "no separate background margin detected."
        )

    return CheckResult(
        name="card_boundary_aspect",
        display_name="Card Boundary & Aspect Ratio",
        category="geometry",
        status=status,
        evidence=evidence,
        metric_value=f"AR {aspect:.2f}",
    )


def _check_skew_and_cropping(
    preprocess: PreprocessResult | None,
    card_rgb: np.ndarray,
    cfg: ImageCheckConfig,
) -> CheckResult:
    """Assess tilt/skew angle and check whether text/content is clipped at image edges."""
    skew = abs(preprocess.estimated_skew_degrees) if preprocess else 0.0

    # Edge-clipping heuristic: measure gradients crossing *perpendicular* to each border
    # (dx along top/bottom edges, dy along left/right edges). A uniform card border line
    # has near-zero tangential gradient, whereas cropped text/portraits produce strong crossings.
    gray = cv2.cvtColor(card_rgb, cv2.COLOR_RGB2GRAY)
    border = 4
    if gray.shape[0] > 30 and gray.shape[1] > 30:
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        top_cross = gx[:border, :] > 85.0
        bot_cross = gx[-border:, :] > 85.0
        left_cross = gy[:, :border] > 85.0
        right_cross = gy[:, -border:] > 85.0
        border_density = float(
            np.count_nonzero(top_cross)
            + np.count_nonzero(bot_cross)
            + np.count_nonzero(left_cross)
            + np.count_nonzero(right_cross)
        ) / float(top_cross.size + bot_cross.size + left_cross.size + right_cross.size)
    else:
        border_density = 0.0

    cropped_warning = border_density > cfg.border_edge_clip_threshold

    if skew >= cfg.skew_fail_degrees:
        status = CheckStatus.FAIL
        evidence = (
            f"Severe card skew/rotation detected ({skew:.1f}°). "
            "Please capture the card flat and aligned horizontally."
        )
    elif skew >= cfg.skew_warn_degrees or cropped_warning:
        status = CheckStatus.WARNING
        parts = []
        if skew >= cfg.skew_warn_degrees:
            parts.append(f"moderate tilt ({skew:.1f}°)")
        if cropped_warning:
            parts.append("content edges very close to image border (possible cropping)")
        evidence = "Geometry warning: " + "; ".join(parts) + "."
    else:
        status = CheckStatus.PASS
        evidence = f"Card alignment and framing are within normal limits (skew {skew:.1f}°)."

    return CheckResult(
        name="skew_and_cropping",
        display_name="Skew & Cropping",
        category="geometry",
        status=status,
        evidence=evidence,
        metric_value=f"{skew:.1f}° tilt",
    )


def run_image_checks(
    image: PreprocessResult | np.ndarray,
    template_config: dict[str, Any] | None = None,
    config: ImageCheckConfig | None = None,
) -> list[CheckResult]:
    """Run all practical image-quality, geometry, and optional template checks."""
    cfg = config or DEFAULT_CONFIG.image_checks

    if isinstance(image, PreprocessResult):
        preprocess = image
        original_rgb = image.original_rgb
        card_rgb = image.card_rgb
    else:
        preprocess = None
        original_rgb = np.asarray(image, dtype=np.uint8)
        card_rgb = original_rgb

    checks: list[CheckResult] = [
        _check_blur(card_rgb, cfg),
        _check_resolution(original_rgb, cfg),
        _check_glare(card_rgb, cfg),
        _check_boundary_and_aspect(preprocess, card_rgb, cfg),
        _check_skew_and_cropping(preprocess, card_rgb, cfg),
    ]
    checks.extend(run_template_checks(card_rgb, template_config=template_config))
    return checks
