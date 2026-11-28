"""Train several model configurations, compare them and save the results.

Writes reports/experiment_results.csv and reports/best_params.json.

Usage:
    python scripts/run_experiments.py --data data/raw/train.csv
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow  # noqa: E402  (needs the project root on sys.path first)

from src.model.experiments import RESULT_PARAM_COLUMNS, run_experiments, select_best  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    """Run all configurations and persist the comparison."""
    parser = argparse.ArgumentParser(description="Train and compare model configurations")
    parser.add_argument("--data", default="data/raw/train.csv")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    results = run_experiments(args.data)
    best = select_best(results)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "experiment_results.csv", index=False)
    best_params = {key: best[key] for key in RESULT_PARAM_COLUMNS}
    best_params["name"] = best["name"]
    (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2, default=float))

    shown = results.drop(columns=["run_id"]).round({"rmse": 0, "mae": 0, "r2": 4, "rmsle": 4, "cv_rmsle": 4})
    print(shown.to_string(index=False))
    print(f"\nBest by cv_rmsle: {best['name']} ({best['cv_rmsle']:.4f})")


if __name__ == "__main__":
    main()
