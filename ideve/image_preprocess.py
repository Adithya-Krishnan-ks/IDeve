"""Upload validation and OpenCV image preprocessing for IDeve.

All image handling occurs strictly in memory; uploaded images are never written
to disk by default.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ideve.config import DEFAULT_CONFIG, PreprocessConfig, UploadConfig
from ideve.schemas import PreprocessResult, ValidatedImage, ValidationError


def validate_upload(
    file_bytes: bytes,
    filename: str,
    config: UploadConfig | None = None,
) -> ValidatedImage:
    """Validate uploaded bytes for size, extension, format integrity, and dimensions.

    Raises:
        ValidationError: If the upload is empty, oversized, unsupported, corrupt,
            or below the minimum valid image dimension.
    """
    cfg = config or DEFAULT_CONFIG.upload

    if not file_bytes:
        raise ValidationError("Uploaded file is empty. Please select a valid JPG or PNG image.")

    size_bytes = len(file_bytes)
    if size_bytes > cfg.max_file_size_bytes:
        max_mb = cfg.max_file_size_bytes / (1024 * 1024)
        actual_mb = size_bytes / (1024 * 1024)
        raise ValidationError(
            f"Uploaded file is too large ({actual_mb:.2f} MB). Maximum allowed size is {max_mb:.0f} MB."
        )

    ext = Path(filename or "").suffix.lower()
    if ext not in cfg.allowed_extensions:
        allowed = ", ".join(e.lstrip(".").upper() for e in cfg.allowed_extensions)
        raise ValidationError(
            f"Unsupported file extension '{ext or 'none'}'. Supported formats: {allowed}."
        )

    # Verify image content integrity rather than trusting the filename alone.
    try:
        with Image.open(io.BytesIO(file_bytes)) as probe:
            detected_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValidationError(
            "Unable to decode uploaded image. The file may be corrupt or not a valid image."
        ) from exc

    if detected_format not in cfg.allowed_formats:
        raise ValidationError(
            f"File content format '{detected_format or 'UNKNOWN'}' is not supported. "
            "Only genuine JPEG and PNG images are accepted."
        )

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.load()
            exif = img.getexif()
            orientation = exif.get(274, 1) if exif else 1
            exif_rotated = orientation not in (1, None)
            oriented = ImageOps.exif_transpose(img)
            rgb_img = oriented.convert("RGB")
            rgb_array = np.asarray(rgb_img, dtype=np.uint8)
    except Exception as exc:
        raise ValidationError("Failed to read pixel data from the uploaded image.") from exc

    if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
        raise ValidationError("Uploaded image does not contain valid RGB channels.")

    height, width = rgb_array.shape[:2]
    if min(width, height) < cfg.hard_min_dimension_px:
        raise ValidationError(
            f"Image dimensions ({width}x{height}px) are too small to inspect. "
            f"Minimum shorter side is {cfg.hard_min_dimension_px}px."
        )

    return ValidatedImage(
        filename=Path(filename).name if filename else "uploaded_card.png",
        image_format=detected_format,
        size_bytes=size_bytes,
        width=width,
        height=height,
        rgb_array=rgb_array,
        exif_rotated=exif_rotated,
    )


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _detect_card_quadrilateral(
    rgb: np.ndarray,
    cfg: PreprocessConfig,
) -> tuple[np.ndarray | None, float | None]:
    """Attempt to locate a clear rectangular card boundary within the image.

    Returns (ordered_quad_in_original_coords, aspect_ratio) or (None, None).
    """
    h, w = rgb.shape[:2]
    scale = 1.0
    max_dim = max(h, w)
    if max_dim > 900:
        scale = 900.0 / max_dim
        small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = rgb

    sh, sw = small.shape[:2]
    img_area = float(sh * sw)

    # Multi-channel edge map ensures colored card headers (e.g. dark navy on dark desk)
    # remain distinguishable from the background instead of vanishing in grayscale.
    blurred_rgb = cv2.GaussianBlur(small, (5, 5), 0)
    edges_r = cv2.Canny(blurred_rgb[:, :, 0], 30, 110)
    edges_g = cv2.Canny(blurred_rgb[:, :, 1], 30, 110)
    edges_b = cv2.Canny(blurred_rgb[:, :, 2], 30, 110)
    edges = np.maximum(np.maximum(edges_r, edges_g), edges_b)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        area_ratio = area / img_area
        if not (cfg.min_card_area_ratio <= area_ratio <= cfg.max_card_area_ratio):
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        quad_small = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
        width_top = np.linalg.norm(quad_small[1] - quad_small[0])
        width_bot = np.linalg.norm(quad_small[2] - quad_small[3])
        height_right = np.linalg.norm(quad_small[2] - quad_small[1])
        height_left = np.linalg.norm(quad_small[3] - quad_small[0])

        est_w = max(width_top, width_bot)
        est_h = max(height_right, height_left)
        if est_h < 20 or est_w < 20:
            continue

        aspect = max(est_w, est_h) / min(est_w, est_h)
        if not (cfg.card_aspect_min <= aspect <= cfg.card_aspect_max):
            continue

        quad_orig = quad_small / scale
        return quad_orig, float(est_w / est_h)

    return None, None


def _warp_perspective_card(rgb: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Apply four-point perspective transform to produce a straight card crop."""
    tl, tr, br, bl = quad
    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_width = max(int(round(max(width_a, width_b))), 100)

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_height = max(int(round(max(height_a, height_b))), 100)

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    warped = cv2.warpPerspective(rgb, matrix, (max_width, max_height), flags=cv2.INTER_CUBIC)
    return warped


def _estimate_skew_degrees(rgb: np.ndarray) -> float:
    """Estimate dominant horizontal line skew angle in degrees using Hough lines."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    if max(h, w) > 900:
        scale = 900.0 / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_line_len = max(40, int(gray.shape[1] * 0.12))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=min_line_len,
        maxLineGap=12,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = line
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        if abs(dx) < 1e-3:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        # Keep near-horizontal lines within +/- 35 degrees
        if -35.0 <= angle <= 35.0:
            angles.append(angle)

    if not angles:
        return 0.0

    # Use median to stay robust against diagonal graphics or portrait edges
    return float(np.median(angles))


def _enhance_for_ocr(rgb: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Resize, gently denoise, and apply mild CLAHE contrast enhancement for OCR.

    Avoids aggressive sharpening that could fabricate text artefacts.
    """
    h, w = rgb.shape[:2]
    target_w = w
    if w > cfg.target_max_width:
        target_w = cfg.target_max_width
    elif w < cfg.target_min_width:
        target_w = cfg.target_min_width

    if target_w != w:
        scale = target_w / float(w)
        target_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        working = cv2.resize(rgb, (target_w, target_h), interpolation=interp)
    else:
        working = rgb.copy()

    # Mild edge-preserving bilateral denoise
    denoised = cv2.bilateralFilter(
        working,
        d=cfg.denoise_diameter,
        sigmaColor=cfg.denoise_sigma_color,
        sigmaSpace=cfg.denoise_sigma_space,
    )

    # Gentle CLAHE on luminance channel only to preserve natural color fidelity
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=cfg.clahe_tile_grid_size,
    )
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    enhanced_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return enhanced_rgb


def preprocess_image(
    image: ValidatedImage | np.ndarray,
    config: PreprocessConfig | None = None,
) -> PreprocessResult:
    """Run orientation preservation, optional card boundary extraction, and OCR enhancement."""
    cfg = config or DEFAULT_CONFIG.preprocess
    notes: list[str] = []

    if isinstance(image, ValidatedImage):
        original_rgb = image.rgb_array.copy()
        if image.exif_rotated:
            notes.append("Applied EXIF orientation correction.")
    else:
        original_rgb = np.asarray(image, dtype=np.uint8).copy()

    orig_h, orig_w = original_rgb.shape[:2]
    skew_before = _estimate_skew_degrees(original_rgb)

    quad, quad_aspect = _detect_card_quadrilateral(original_rgb, cfg)
    card_boundary_detected = False
    card_quad_pts: list[tuple[int, int]] | None = None

    if quad is not None:
        # Check if the quad is meaningfully inset from the full image border
        # (avoid distorting an already tightly cropped card scan).
        x_coords = quad[:, 0]
        y_coords = quad[:, 1]
        quad_area = float(cv2.contourArea(quad))
        full_area = float(orig_w * orig_h)
        coverage = quad_area / max(full_area, 1.0)
        card_boundary_detected = True
        card_quad_pts = [(int(round(px)), int(round(py))) for px, py in quad]

        if coverage < 0.94:
            card_rgb = _warp_perspective_card(original_rgb, quad)
            notes.append(
                f"Detected card quadrilateral ({coverage * 100:.1f}% of frame) "
                "and applied perspective correction."
            )
            detected_aspect = card_rgb.shape[1] / float(max(card_rgb.shape[0], 1))
        else:
            card_rgb = original_rgb.copy()
            detected_aspect = quad_aspect or (orig_w / float(max(orig_h, 1)))
            notes.append("Card boundary fills frame; preserved full card geometry.")
    else:
        card_rgb = original_rgb.copy()
        detected_aspect = orig_w / float(max(orig_h, 1))
        notes.append(
            "No separate outer card contour isolated; proceeding with full image frame."
        )

    # Re-estimate skew on the working card image (if perspective warp fixed skew, reflect that)
    effective_skew = _estimate_skew_degrees(card_rgb) if card_boundary_detected else skew_before

    # If image is moderately tilted (>2.5 deg and <=25 deg) without perspective correction,
    # create a deskewed OCR copy so text recognition handles tilted captures gracefully.
    ocr_source = card_rgb
    if not card_boundary_detected and 2.5 < abs(effective_skew) <= 25.0:
        ch, cw = card_rgb.shape[:2]
        center = (cw / 2.0, ch / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, effective_skew, 1.0)
        ocr_source = cv2.warpAffine(
            card_rgb,
            rot_mat,
            (cw, ch),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        notes.append(f"Applied deskew rotation ({effective_skew:+.1f} deg) to OCR working copy.")

    ocr_image = _enhance_for_ocr(ocr_source, cfg)
    notes.append(
        f"Prepared OCR working image ({ocr_image.shape[1]}x{ocr_image.shape[0]}px) "
        "with mild denoising and CLAHE contrast enhancement."
    )

    return PreprocessResult(
        original_rgb=original_rgb,
        card_rgb=card_rgb,
        ocr_image=ocr_image,
        card_boundary_detected=card_boundary_detected,
        card_quad=card_quad_pts,
        detected_aspect_ratio=round(float(detected_aspect), 3),
        estimated_skew_degrees=round(float(effective_skew), 2),
        notes=notes,
    )
