"""Send rows from the Kaggle test set to the /predict endpoint.

The API logs every request and prediction, which feeds the Evidently
drift report shown in the Streamlit dashboard.

Usage:
    python scripts/send_traffic.py --url http://127.0.0.1:8000 --rows 200
"""

import argparse
from typing import Any

import pandas as pd
import requests

BATCH_SIZE = 50


def load_instances(path: str, rows: int) -> list[dict[str, Any]]:
    """Load test rows as JSON-serialisable dictionaries (NaN becomes None).

    Args:
        path: Path to the test CSV.
        rows: Number of rows to load.

    Returns:
        List of feature dictionaries.
    """
    df = pd.read_csv(path).head(rows)
    cleaned = df.astype(object).where(df.notna(), None)
    return cleaned.to_dict(orient="records")  # type: ignore[return-value]


def main() -> None:
    """Send test rows to the API in batches and print a summary."""
    parser = argparse.ArgumentParser(description="Send test traffic to the API")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--data", default="data/raw/test.csv")
    parser.add_argument("--rows", type=int, default=200)
    args = parser.parse_args()

    instances = load_instances(args.data, args.rows)
    sent = 0
    for start in range(0, len(instances), BATCH_SIZE):
        batch = instances[start:start + BATCH_SIZE]
        resp = requests.post(f"{args.url}/predict", json={"instances": batch}, timeout=120)
        resp.raise_for_status()
        sent += resp.json()["count"]
    print(f"Sent {sent} rows, all predictions logged.")


if __name__ == "__main__":
    main()
