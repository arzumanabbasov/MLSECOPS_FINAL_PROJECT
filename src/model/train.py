"""Model training module with MLflow tracking."""

import logging
import pickle
from pathlib import Path
from typing import Any, Optional

import mlflow
import mlflow.artifacts as mlflow_artifacts
import mlflow.sklearn as mlflow_sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

from src.data.preprocessing import (
    load_data,
    log_transform_target,
    preprocess,
    split_features_target,
)

logger = logging.getLogger(__name__)

MODEL_NAME: str = "house-prices-model"
ARTIFACTS_DIR: str = "artifacts"
DEFAULT_DATA_PATH: str = "data/raw/train.csv"


def compute_metrics(
    y_true: NDArray[Any],
    y_pred: NDArray[Any],
) -> dict[str, float]:
    """Compute regression evaluation metrics.

    Args:
        y_true: Ground truth target values.
        y_pred: Model predictions.

    Returns:
        Dictionary of metric name to value.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    rmsle = float(
        np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(np.maximum(y_pred, 0))))
    )
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "rmsle": rmsle,
    }


def get_default_model_params() -> dict[str, Any]:
    """Return default hyperparameters for GradientBoostingRegressor.

    Returns:
        Dictionary of hyperparameter names to values.
    """
    return {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_samples_leaf": 15,
        "max_features": 0.8,
        "loss": "huber",
        "random_state": 42,
    }


def train_model(
    data_path: str = DEFAULT_DATA_PATH,
    model_params: Optional[dict[str, Any]] = None,
    test_size: float = 0.2,
    experiment_name: str = "house-prices",
    register_model: bool = True,
    run_name: Optional[str] = None,
) -> dict[str, Any]:
    """Train a GradientBoostingRegressor and track with MLflow.

    Args:
        data_path: Path to training CSV file.
        model_params: Hyperparameters for the model.
        test_size: Fraction of data used for validation.
        experiment_name: MLflow experiment name.
        register_model: Whether to register model in MLflow Model Registry.
        run_name: Optional readable name for the MLflow run.

    Returns:
        Dictionary with run_id, metrics, and artifact paths.
    """
    if model_params is None:
        model_params = get_default_model_params()

    # Set up MLflow
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        logger.info("MLflow run started: %s", run_id)

        # Load and preprocess data
        df_raw = load_data(data_path)
        df_processed, encoders, scaler = preprocess(df_raw, fit=True)
        X, y = split_features_target(df_processed)

        # Log-transform target
        y_log = log_transform_target(y)

        # Train/validation split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_log, test_size=test_size, random_state=42
        )

        # Log parameters
        mlflow.log_params(model_params)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("n_train_samples", len(X_train))
        mlflow.log_param("n_val_samples", len(X_val))
        mlflow.log_param("n_features", X.shape[1])

        # Train model
        model = GradientBoostingRegressor(**model_params)
        model.fit(X_train, y_train)
        logger.info("Model training complete.")

        # Evaluate
        y_pred_log = model.predict(X_val)
        y_pred = np.expm1(y_pred_log)
        y_val_orig = np.expm1(np.asarray(y_val))

        metrics = compute_metrics(y_val_orig, y_pred)
        logger.info("Validation metrics: %s", metrics)

        # Cross-validation score (RMSLE)
        cv_scores = cross_val_score(
            model, X, y_log,
            scoring="neg_root_mean_squared_error",
            cv=5,
        )
        cv_rmsle = float(-cv_scores.mean())
        mlflow.log_metric("cv_rmsle", cv_rmsle)

        # Log metrics
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        # Save artifacts locally
        artifacts_path = Path(ARTIFACTS_DIR)
        artifacts_path.mkdir(parents=True, exist_ok=True)

        encoders_path = artifacts_path / "encoders.pkl"
        scaler_path = artifacts_path / "scaler.pkl"
        feature_names_path = artifacts_path / "feature_names.pkl"

        with open(encoders_path, "wb") as f:
            pickle.dump(encoders, f)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        with open(feature_names_path, "wb") as f:
            pickle.dump(list(X.columns), f)

        # Log artifacts to MLflow
        mlflow.log_artifact(str(encoders_path))
        mlflow.log_artifact(str(scaler_path))
        mlflow.log_artifact(str(feature_names_path))

        # Log model (pickle format for sklearn tree-based model compatibility)
        signature = infer_signature(X_train, y_pred_log)
        model_info = mlflow_sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            serialization_format="pickle",
            registered_model_name=MODEL_NAME if register_model else None,
        )

        logger.info("Model logged to MLflow: %s", model_info.model_uri)

        return {
            "run_id": run_id,
            "metrics": metrics,
            "cv_rmsle": cv_rmsle,
            "model_uri": model_info.model_uri,
            "encoders_path": str(encoders_path),
            "scaler_path": str(scaler_path),
            "feature_names_path": str(feature_names_path),
        }


def load_latest_model() -> tuple[Any, dict[str, Any], Any, list[str]]:
    """Load the latest registered model and its preprocessing artifacts.

    Returns:
        Tuple of (model, encoders, scaler, feature_names).

    Raises:
        RuntimeError: If no registered model is found.
    """
    client = MlflowClient()
    run_id: Optional[str] = None

    try:
        versions = client.get_latest_versions(MODEL_NAME)
        if not versions:
            raise RuntimeError(f"No versions found for model '{MODEL_NAME}'")
        latest = versions[-1]
        model_uri = f"models:/{MODEL_NAME}/{latest.version}"
        run_id = str(latest.run_id)
    except Exception:
        # Fallback: load from the local artifacts directory
        artifacts_path = Path(ARTIFACTS_DIR)
        if not (artifacts_path / "encoders.pkl").exists():
            raise RuntimeError(
                "No trained model found. Please run training first."
            )
        model_uri = str(artifacts_path / "model")

    model = mlflow_sklearn.load_model(model_uri)

    # Preprocessing artifacts must come from the same run as the model,
    # otherwise the feature space can silently differ from the one it was fitted on.
    if run_id is not None:
        encoders = _load_pickle(_fetch_run_artifact(run_id, "encoders.pkl"))
        scaler = _load_pickle(_fetch_run_artifact(run_id, "scaler.pkl"))
        feature_names: list[str] = _load_pickle(_fetch_run_artifact(run_id, "feature_names.pkl"))
    else:
        artifacts_path = Path(ARTIFACTS_DIR)
        encoders = _load_pickle(artifacts_path / "encoders.pkl")
        scaler = _load_pickle(artifacts_path / "scaler.pkl")
        feature_names = _load_pickle(artifacts_path / "feature_names.pkl")

    logger.info("Loaded model and artifacts from %s", model_uri)
    return model, encoders, scaler, feature_names


def _fetch_run_artifact(run_id: str, name: str) -> Path:
    """Download one artifact logged to an MLflow run.

    Args:
        run_id: MLflow run ID that produced the model.
        name: Artifact file name.

    Returns:
        Local path of the downloaded file.
    """
    return Path(mlflow_artifacts.download_artifacts(artifact_uri=f"runs:/{run_id}/{name}"))


def _load_pickle(path: Path) -> Any:
    """Load a pickled object from disk.

    Args:
        path: Path to the pickle file.

    Returns:
        The unpickled object.
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def get_feature_importance(
    model: Any,
    feature_names: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """Extract feature importance from a trained model.

    Args:
        model: Trained sklearn model with feature_importances_ attribute.
        feature_names: List of feature names.
        top_n: Number of top features to return.

    Returns:
        DataFrame of feature importances sorted by importance.
    """
    if not hasattr(model, "feature_importances_"):
        raise AttributeError("Model does not have feature_importances_ attribute.")

    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False).head(top_n)

    return importance_df
