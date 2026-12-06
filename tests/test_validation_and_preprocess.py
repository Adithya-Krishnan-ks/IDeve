"""Unit tests for upload validation and OpenCV image preprocessing."""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from ideve.config import UploadConfig
from ideve.image_preprocess import preprocess_image, validate_upload
from ideve.schemas import ValidationError


def _make_png_bytes(width: int = 800, height: int = 500, color=(240, 244, 248)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(width: int = 800, height: int = 500, orientation: int | None = None) -> bytes:
    img = Image.new("RGB", (width, height), color=(235, 240, 246))
    buf = io.BytesIO()
    if orientation is not None:
        exif = img.getexif()
        exif[274] = orientation
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


def test_validate_upload_valid_png_and_jpeg() -> None:
    png_res = validate_upload(_make_png_bytes(900, 560), "card.png")
    assert png_res.image_format == "PNG"
    assert png_res.width == 900
    assert png_res.height == 560
    assert png_res.rgb_array.shape == (560, 900, 3)

    jpg_res = validate_upload(_make_jpeg_bytes(900, 560), "card.jpg")
    assert jpg_res.image_format == "JPEG"
    assert jpg_res.width == 900


def test_validate_upload_rejects_empty_and_oversized() -> None:
    with pytest.raises(ValidationError, match="empty"):
        validate_upload(b"", "empty.png")

    tiny_limit = UploadConfig(max_file_size_bytes=512)
    with pytest.raises(ValidationError, match="too large"):
        validate_upload(_make_png_bytes(800, 500), "big.png", config=tiny_limit)


def test_validate_upload_rejects_unsupported_and_corrupt() -> None:
    with pytest.raises(ValidationError, match="Unsupported file extension"):
        validate_upload(b"%PDF-1.4 fake pdf", "document.pdf")

    # Spoofed extension with non-image content must be rejected
    with pytest.raises(ValidationError, match="Unable to decode"):
        validate_upload(b"%PDF-1.4 actually a pdf", "spoofed.jpg")

    with pytest.raises(ValidationError, match="Unable to decode"):
        validate_upload(b"\x89PNG\r\n\x1a\ncorrupt_bytes", "corrupt.png")


def test_validate_upload_rejects_tiny_dimensions() -> None:
    with pytest.raises(ValidationError, match="too small"):
        validate_upload(_make_png_bytes(80, 60), "tiny.png")


def test_validate_upload_applies_exif_rotation() -> None:
    # Portrait 500x800 image tagged with EXIF orientation 6 (90 deg CW) -> becomes 800x500
    jpg_bytes = _make_jpeg_bytes(500, 800, orientation=6)
    validated = validate_upload(jpg_bytes, "rotated.jpeg")
    assert validated.exif_rotated is True
    assert validated.width == 800
    assert validated.height == 500


def test_preprocess_detects_card_on_contrasting_background() -> None:
    # Dark desk canvas with a bright rectangular ID card inside
    canvas = np.full((800, 1200, 3), 25, dtype=np.uint8)
    cv2.rectangle(canvas, (180, 140), (1020, 670), (242, 245, 249), thickness=-1)
    cv2.rectangle(canvas, (180, 140), (1020, 260), (22, 48, 86), thickness=-1)

    res = preprocess_image(canvas)
    assert res.card_boundary_detected is True
    assert res.card_quad is not None and len(res.card_quad) == 4
    assert res.detected_aspect_ratio is not None
    assert 1.3 <= res.detected_aspect_ratio <= 1.85
    assert res.ocr_image.ndim == 3 and res.ocr_image.shape[2] == 3
