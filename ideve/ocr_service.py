"""EasyOCR service wrapper for IDeve.

Initializes the EasyOCR reader once per process and returns structured text
detections with bounding boxes and confidence values. Never fabricates OCR
outputs and never logs personal data.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ideve.config import DEFAULT_CONFIG, OCRConfig
from ideve.schemas import OCRDetection, PreprocessResult

_READER_LOCK = threading.Lock()
_CACHED_READERS: dict[tuple[tuple[str, ...], bool], Any] = {}


class OCRError(RuntimeError):
    """Raised when the local OCR engine cannot initialize or process an image."""


def get_ocr_reader(config: OCRConfig | None = None) -> Any:
    """Return a cached EasyOCR Reader instance initialized once per process."""
    cfg = config or DEFAULT_CONFIG.ocr
    key = (tuple(cfg.languages), bool(cfg.use_gpu))

    with _READER_LOCK:
        reader = _CACHED_READERS.get(key)
        if reader is not None:
            return reader

        try:
            import easyocr  # Local import keeps unit tests fast when OCR is mocked
        except ImportError as exc:
            raise OCRError(
                "EasyOCR is not installed in the active Python environment. "
                "Install dependencies from requirements.txt."
            ) from exc

        try:
            model_dir = cfg.model_storage_dir
            user_net_dir = model_dir / "user_network"
            model_dir.mkdir(parents=True, exist_ok=True)
            user_net_dir.mkdir(parents=True, exist_ok=True)
            reader = easyocr.Reader(
                list(cfg.languages),
                gpu=cfg.use_gpu,
                model_storage_directory=str(model_dir),
                user_network_directory=str(user_net_dir),
                verbose=False,
            )
        except Exception as exc:
            raise OCRError(
                f"Failed to initialize local EasyOCR model: {type(exc).__name__}"
            ) from exc

        _CACHED_READERS[key] = reader
        return reader


def run_ocr(
    image: PreprocessResult | np.ndarray,
    config: OCRConfig | None = None,
) -> list[OCRDetection]:
    """Run EasyOCR on the preprocessed image and return structured detections."""
    cfg = config or DEFAULT_CONFIG.ocr
    target_img = image.ocr_image if isinstance(image, PreprocessResult) else np.asarray(image)

    if target_img is None or target_img.size == 0:
        raise OCRError("Cannot run OCR on an empty image.")

    reader = get_ocr_reader(cfg)

    try:
        raw_results = reader.readtext(target_img, detail=1, paragraph=False)
    except Exception as exc:
        raise OCRError(f"OCR execution failed: {type(exc).__name__}") from exc

    detections: list[OCRDetection] = []
    for item in raw_results:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        bbox_raw, text_raw, conf_raw = item[0], item[1], item[2]
        text = str(text_raw).strip()
        if not text:
            continue

        bbox = [(float(pt[0]), float(pt[1])) for pt in bbox_raw]
        confidence = max(0.0, min(1.0, float(conf_raw)))
        detections.append(OCRDetection(text=text, bbox=bbox, confidence=confidence))

    return detections
