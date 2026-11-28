"""Prediction module."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocessing import (
    add_engineered_features,
    encode_categorical_features,
    handle_missing_values,
    scale_features,
)

logger = logging.getLogger(__name__)


def prepare_inference_features(
    df: pd.DataFrame,
    encoders: dict[str, Any],
    scaler: Any,
    feature_names: list[str],
) -> pd.DataFrame:
    """Prepare raw inference data through the preprocessing pipeline.

    Applies the same transformations as training (missing values,
    feature engineering, encoding, scaling) without refitting.

    Args:
        df: Raw input DataFrame (must have 'Id' or feature columns).
        encoders: Fitted label encoders from training.
        scaler: Fitted StandardScaler from training.
        feature_names: Feature column order from training.

    Returns:
        DataFrame aligned to the training feature space.
    """
    df = df.copy()

    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    # Columns that were categorical at training time but are absent from the
    # request are treated as "None" (feature not present), like in training.
    for col in encoders:
        if col not in df.columns:
            df[col] = "None"

    # Same preprocessing steps as training
    df = handle_missing_values(df)
    df = add_engineered_features(df)
    df, _ = encode_categorical_features(df, encoders=encoders, fit=False)

    # Add any columns the scaler expects but are absent (pad with 0)
    if hasattr(scaler, "feature_names_in_"):
        expected_num_cols: list[str] = list(scaler.feature_names_in_)
    else:
        expected_num_cols = df.select_dtypes(include=["number"]).columns.tolist()

    for col in expected_num_cols:
        if col not in df.columns:
            df[col] = 0.0

    df, _ = scale_features(df, scaler=scaler, fit=False, feature_cols=expected_num_cols)

    # Align to training feature space
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0.0

    if feature_names:
        df = df[feature_names]

    logger.info("Inference features prepared: shape %s", df.shape)
    return df


def make_prediction(
    model: Any,
    df_raw: pd.DataFrame,
    encoders: dict[str, Any],
    scaler: Any,
    feature_names: list[str],
) -> pd.Series:
    """Generate price predictions from raw input data.

    Args:
        model: Trained regression model.
        df_raw: Raw input DataFrame with feature columns.
        encoders: Fitted label encoders.
        scaler: Fitted StandardScaler.
        feature_names: Feature column order from training.

    Returns:
        Series of predicted prices (original scale).
    """
    X = prepare_inference_features(df_raw, encoders, scaler, feature_names)
    preds_log = model.predict(X)
    preds = np.expm1(preds_log)

    logger.info("Generated %d predictions.", len(preds))
    return pd.Series(preds, index=df_raw.index if df_raw.index is not None else None)
