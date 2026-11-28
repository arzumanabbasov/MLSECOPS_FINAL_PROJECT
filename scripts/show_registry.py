"""Print experiments, runs and registered model versions from the MLflow server.

Usage:
    python scripts/show_registry.py
"""

import os

import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "house-prices-model"


def main() -> None:
    """List every experiment with its runs, then the registered model versions."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()

    for experiment in client.search_experiments():
        print(f"experiment {experiment.experiment_id}: {experiment.name}")
        for run in client.search_runs([experiment.experiment_id]):
            metrics = run.data.metrics
            print(
                f"  {run.info.run_name:<28} {run.info.run_id[:8]}  "
                f"rmse={metrics.get('rmse', float('nan')):>9.0f}  "
                f"n_estimators={run.data.params.get('n_estimators')}"
            )

    print("registered versions:")
    for version in client.search_model_versions(f"name='{MODEL_NAME}'"):
        print(f"  v{version.version}  run={version.run_id[:8]}")


if __name__ == "__main__":
    main()
