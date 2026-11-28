"""Download the House Prices dataset using the Kaggle API.

Usage:
    python scripts/download_data.py

Requires KAGGLE_USERNAME and KAGGLE_KEY environment variables,
or a ~/.kaggle/kaggle.json credentials file.
"""

import logging
import os
import shutil
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
COMPETITION = "house-prices-advanced-regression-techniques"


def download_dataset() -> None:
    """Download competition data using kaggle CLI (if available)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import kaggle  # type: ignore[import-untyped]
    except ImportError:
        logger.error(
            "kaggle package not installed. Install with: pip install kaggle"
        )
        raise SystemExit(1)

    kaggle.api.competition_download_file(
        competition=COMPETITION, file_name="train.csv", path=str(RAW_DIR)
    )
    kaggle.api.competition_download_file(
        competition=COMPETITION, file_name="test.csv", path=str(RAW_DIR)
    )

    logger.info("Dataset downloaded to %s", RAW_DIR)


if __name__ == "__main__":
    download_dataset()
