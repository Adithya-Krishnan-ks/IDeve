"""Pre-download and verify local EasyOCR English weights for IDeve."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ideve.config import DEFAULT_CONFIG
from ideve.ocr_service import get_ocr_reader


def main() -> None:
    print(f"Initializing EasyOCR reader (model dir: {DEFAULT_CONFIG.ocr.model_storage_dir})...")
    get_ocr_reader()
    print("EasyOCR English weights are ready for offline local execution.")


if __name__ == "__main__":
    main()
