"""Run production training on the real Kaggle dataset.

Usage:
    python scripts/train_production.py
"""

import logging
import os
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


def main() -> None:
    """Train the production model and register it in MLflow."""
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_URI)

    from src.model.train import train_model

    logger.info("Starting training on real Kaggle data...")
    result = train_model(
        data_path="data/raw/train.csv",
        model_params={
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_samples_leaf": 15,
            "max_features": 0.8,
            "loss": "huber",
            "random_state": 42,
        },
        test_size=0.2,
        experiment_name="house-prices",
        register_model=True,
    )

    print("=== TRAINING COMPLETE ===")
    print(f"Run ID:   {result['run_id']}")
    print(f"RMSE:     ${result['metrics']['rmse']:,.0f}")
    print(f"MAE:      ${result['metrics']['mae']:,.0f}")
    print(f"R2:       {result['metrics']['r2']:.4f}")
    print(f"RMSLE:    {result['metrics']['rmsle']:.4f}")
    print(f"CV RMSLE: {result['cv_rmsle']:.4f}")
    print(f"Model URI: {result['model_uri']}")


if __name__ == "__main__":
    main()
