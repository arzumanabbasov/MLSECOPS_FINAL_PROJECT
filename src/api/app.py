"""FastAPI application for House Prices ML service."""

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

from src.api.logger import log_prediction, log_request
from src.api.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TrainRequest,
    TrainResponse,
)
from src.model.predict import make_prediction
from src.model.train import MODEL_NAME, load_latest_model, train_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Global state for lazy-loaded model
_model_state: dict[str, Any] = {
    "model": None,
    "encoders": None,
    "scaler": None,
    "feature_names": None,
    "model_version": None,
}

MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")


def _configure_mlflow() -> None:
    """Configure MLflow tracking URI."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    logger.info("MLflow tracking URI: %s", MLFLOW_TRACKING_URI)


def _try_load_model() -> None:
    """Attempt to load the latest model at startup (best-effort)."""
    try:
        model, encoders, scaler, feature_names = load_latest_model()
        _model_state["model"] = model
        _model_state["encoders"] = encoders
        _model_state["scaler"] = scaler
        _model_state["feature_names"] = feature_names

        client = MlflowClient()
        try:
            versions = client.get_latest_versions(MODEL_NAME)
            if versions:
                _model_state["model_version"] = versions[-1].version
        except Exception:
            _model_state["model_version"] = "unknown"

        logger.info("Model loaded at startup.")
    except Exception as exc:
        logger.warning("No model loaded at startup: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler."""
    _configure_mlflow()
    _try_load_model()
    yield


app = FastAPI(
    title="House Prices ML API",
    description=(
        "REST API for training and predicting house prices using MLflow pipelines."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Health"],
)
def health_check() -> HealthResponse:
    """Check service health and model readiness."""
    return HealthResponse(
        status="ok",
        model_loaded=_model_state["model"] is not None,
        version="1.0.0",
    )


@app.post(
    "/train",
    response_model=TrainResponse,
    status_code=status.HTTP_200_OK,
    summary="Train a new model",
    tags=["Model"],
)
def train(request: TrainRequest) -> TrainResponse:
    """Train a GradientBoostingRegressor with the provided parameters.

    Launches an MLflow run, logs metrics and artifacts, and optionally
    registers the model in the MLflow Model Registry.
    """
    log_request("/train", request.model_dump())
    logger.info("Training requested with params: %s", request.model_dump())

    model_params = {
        "n_estimators": request.n_estimators,
        "learning_rate": request.learning_rate,
        "max_depth": request.max_depth,
        "min_samples_leaf": request.min_samples_leaf,
        "max_features": 0.8,
        "loss": "huber",
        "random_state": 42,
    }

    try:
        result = train_model(
            data_path=request.data_path,
            model_params=model_params,
            test_size=request.test_size,
            experiment_name=request.experiment_name,
            register_model=True,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Training failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {exc}",
        ) from exc

    # Reload model after training
    try:
        model, encoders, scaler, feature_names = load_latest_model()
        _model_state["model"] = model
        _model_state["encoders"] = encoders
        _model_state["scaler"] = scaler
        _model_state["feature_names"] = feature_names
        _model_state["model_version"] = "latest"
    except Exception as exc:
        logger.warning("Could not reload model after training: %s", exc)

    return TrainResponse(
        run_id=result["run_id"],
        metrics=result["metrics"],
        cv_rmsle=result["cv_rmsle"],
        model_uri=result["model_uri"],
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict house prices",
    tags=["Model"],
)
def predict(request: PredictRequest) -> PredictResponse:
    """Generate house price predictions for one or more input instances.

    Returns predicted SalePrice values in original currency scale.
    """
    log_request("/predict", request.model_dump())

    if _model_state["model"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No model is loaded. Please train a model first via /train.",
        )

    try:
        df_raw = pd.DataFrame(request.instances)
        predictions = make_prediction(
            model=_model_state["model"],
            df_raw=df_raw,
            encoders=_model_state["encoders"],
            scaler=_model_state["scaler"],
            feature_names=_model_state["feature_names"],
        )

        pred_list = predictions.tolist()

        # Log each prediction
        for i, (instance, price) in enumerate(zip(request.instances, pred_list)):
            log_prediction(
                run_id=_model_state.get("model_version") or "inference",
                instance_index=i,
                input_features=instance,
                predicted_price=price,
            )

    except Exception as exc:
        logger.exception("Prediction failed.")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Prediction failed: {exc}",
        ) from exc

    return PredictResponse(
        predictions=pred_list,
        count=len(pred_list),
        model_version=str(_model_state.get("model_version")),
    )


@app.get(
    "/",
    summary="Root redirect",
    tags=["Health"],
    include_in_schema=False,
)
def root() -> JSONResponse:
    """Root endpoint — redirect hint to docs."""
    return JSONResponse({"message": "House Prices API. Visit /docs for Swagger UI."})
