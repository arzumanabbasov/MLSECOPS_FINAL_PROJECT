"""Write the preprocessed training data (DVC 'preprocess' stage).

Usage:
    python scripts/preprocess_data.py --data data/raw/train.csv --out data/processed/train_preprocessed.csv
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessing import load_data, preprocess, save_processed_data  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    """Run the preprocessing pipeline on the raw training CSV and save the result."""
    parser = argparse.ArgumentParser(description="Preprocess the House Prices training data")
    parser.add_argument("--data", default="data/raw/train.csv")
    parser.add_argument("--out", default="data/processed/train_preprocessed.csv")
    args = parser.parse_args()

    processed, _, _ = preprocess(load_data(args.data), fit=True)
    save_processed_data(processed, args.out)


if __name__ == "__main__":
    main()
