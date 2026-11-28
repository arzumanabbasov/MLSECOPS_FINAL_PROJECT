"""Request and prediction logging utilities."""

import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

logger = logging.getLogger(__name__)

LOGS_DIR: str = os.getenv("LOGS_DIR", "logs")
REQUEST_LOG_FILE: str = os.path.join(LOGS_DIR, "requests.csv")
PREDICTION_LOG_FILE: str = os.path.join(LOGS_DIR, "predictions.csv")

_lock = Lock()

REQUEST_CSV_HEADERS: list[str] = [
    "timestamp", "endpoint", "payload_size", "raw_payload"
]

PREDICTION_CSV_HEADERS: list[str] = [
    "timestamp", "run_id", "instance_index",
    "input_features", "predicted_price",
]


def _ensure_csv(filepath: str, headers: list[str]) -> None:
    """Create CSV file with headers if it does not exist.

    Args:
        filepath: Path to the CSV file.
        headers: Column headers.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()


def log_request(
    endpoint: str,
    payload: Any,
) -> None:
    """Log an incoming API request.

    Args:
        endpoint: The API endpoint that was called.
        payload: The request payload (will be JSON-serialised).
    """
    try:
        raw = json.dumps(payload, default=str)
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": endpoint,
            "payload_size": len(raw),
            "raw_payload": raw,
        }
        _ensure_csv(REQUEST_LOG_FILE, REQUEST_CSV_HEADERS)
        with _lock:
            with open(REQUEST_LOG_FILE, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=REQUEST_CSV_HEADERS)
                writer.writerow(row)
    except Exception as exc:
        logger.warning("Failed to log request: %s", exc)


def log_prediction(
    run_id: str,
    instance_index: int,
    input_features: dict[str, Any],
    predicted_price: float,
) -> None:
    """Log a single prediction with its input features.

    Args:
        run_id: MLflow run ID or 'inference'.
        instance_index: Index of the instance within the batch.
        input_features: Input feature dictionary.
        predicted_price: Predicted SalePrice.
    """
    try:
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "instance_index": instance_index,
            "input_features": json.dumps(input_features, default=str),
            "predicted_price": predicted_price,
        }
        _ensure_csv(PREDICTION_LOG_FILE, PREDICTION_CSV_HEADERS)
        with _lock:
            with open(PREDICTION_LOG_FILE, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=PREDICTION_CSV_HEADERS)
                writer.writerow(row)
    except Exception as exc:
        logger.warning("Failed to log prediction: %s", exc)


def load_prediction_log() -> list[dict[str, Any]]:
    """Load all logged predictions from CSV.

    Returns:
        List of prediction log dictionaries.
    """
    path = Path(PREDICTION_LOG_FILE)
    if not path.exists():
        return []

    with open(PREDICTION_LOG_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)
