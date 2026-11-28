"""Run the training pipeline from the command line."""

import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    """CLI entry point for training the model."""
    parser = argparse.ArgumentParser(description="Train House Prices model")
    parser.add_argument(
        "--data", default="data/raw/train.csv",
        help="Path to training CSV (default: data/raw/train.csv)"
    )
    parser.add_argument(
        "--n-estimators", type=int, default=500,
        help="Number of boosting stages (default: 500)"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.05,
        help="Learning rate (default: 0.05)"
    )
    parser.add_argument(
        "--max-depth", type=int, default=4,
        help="Max tree depth (default: 4)"
    )
    args = parser.parse_args()

    from src.model.train import train_model

    result = train_model(
        data_path=args.data,
        model_params={
            "n_estimators": args.n_estimators,
            "learning_rate": args.learning_rate,
            "max_depth": args.max_depth,
            "min_samples_leaf": 15,
            "max_features": 0.8,
            "loss": "huber",
            "random_state": 42,
        },
    )

    logger.info("Training complete. Metrics: %s", result["metrics"])


if __name__ == "__main__":
    main()
