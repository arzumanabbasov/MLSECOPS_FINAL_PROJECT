"""Run several model configurations and compare them in MLflow."""

import logging
from typing import Any, Optional

import pandas as pd

from src.model.train import get_default_model_params, train_model

logger = logging.getLogger(__name__)

EXPERIMENT_NAME: str = "house-prices-experiments"
SELECTION_METRIC: str = "cv_rmsle"

# Name -> hyperparameter overrides applied on top of the default parameters.
EXPERIMENT_CONFIGS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "shallow_fast": {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 3, "min_samples_leaf": 10},
    "deep_slow": {"n_estimators": 600, "learning_rate": 0.03, "max_depth": 6, "min_samples_leaf": 20},
    "many_small_steps": {"n_estimators": 1000, "learning_rate": 0.02, "max_depth": 4, "min_samples_leaf": 15},
    "wide_leaves": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 5, "min_samples_leaf": 30},
    "stumps": {"n_estimators": 800, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 10},
}

RESULT_PARAM_COLUMNS: tuple[str, ...] = ("n_estimators", "learning_rate", "max_depth", "min_samples_leaf")


def build_params(overrides: dict[str, Any]) -> dict[str, Any]:
    """Merge hyperparameter overrides into the default parameters.

    Args:
        overrides: Hyperparameters that differ from the defaults.

    Returns:
        Complete hyperparameter dictionary.
    """
    params = get_default_model_params()
    params.update(overrides)
    return params


def run_experiments(
    data_path: str,
    configs: Optional[dict[str, dict[str, Any]]] = None,
    experiment_name: str = EXPERIMENT_NAME,
) -> pd.DataFrame:
    """Train one model per configuration and collect the metrics.

    Models are logged to MLflow but not registered, so the registry (and
    therefore the served model) only changes when a winner is promoted.

    Args:
        data_path: Path to the training CSV.
        configs: Name -> hyperparameter overrides; defaults to ``EXPERIMENT_CONFIGS``.
        experiment_name: MLflow experiment to log the runs to.

    Returns:
        One row per configuration with its parameters, metrics and run ID.
    """
    selected = EXPERIMENT_CONFIGS if configs is None else configs
    rows: list[dict[str, Any]] = []

    for name, overrides in selected.items():
        params = build_params(overrides)
        logger.info("Training configuration '%s': %s", name, overrides or "defaults")
        result = train_model(
            data_path=data_path,
            model_params=params,
            experiment_name=experiment_name,
            register_model=False,
            run_name=name,
        )
        row: dict[str, Any] = {"name": name}
        row.update({key: params[key] for key in RESULT_PARAM_COLUMNS})
        row.update(result["metrics"])
        row["cv_rmsle"] = result["cv_rmsle"]
        row["run_id"] = result["run_id"]
        rows.append(row)

    return pd.DataFrame(rows)


def select_best(results: pd.DataFrame, metric: str = SELECTION_METRIC) -> dict[str, Any]:
    """Pick the configuration with the lowest value of a metric.

    Args:
        results: Output of ``run_experiments``.
        metric: Column to minimise.

    Returns:
        The winning row as a dictionary.

    Raises:
        ValueError: If there are no results or the metric column is missing.
    """
    if results.empty:
        raise ValueError("No experiment results to choose from.")
    if metric not in results.columns:
        raise ValueError(f"Metric '{metric}' not found in results.")

    best_position = int(results[metric].astype(float).to_numpy().argmin())
    return {str(key): value for key, value in results.iloc[best_position].to_dict().items()}
