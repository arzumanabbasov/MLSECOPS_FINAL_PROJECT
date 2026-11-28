"""EvidentlyAI drift monitoring module."""

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

logger = logging.getLogger(__name__)

REPORTS_DIR: str = "reports"


def build_column_mapping(
    target: str = "SalePrice",
    prediction: Optional[str] = "prediction",
    numerical_features: Optional[list[str]] = None,
    categorical_features: Optional[list[str]] = None,
) -> ColumnMapping:
    """Create an Evidently ColumnMapping for the house prices dataset.

    Args:
        target: Name of the target column.
        prediction: Name of the prediction column (None if absent).
        numerical_features: List of numerical feature names.
        categorical_features: List of categorical feature names.

    Returns:
        Configured ColumnMapping object.
    """
    mapping = ColumnMapping()
    mapping.target = target
    mapping.prediction = prediction
    mapping.numerical_features = numerical_features or []
    mapping.categorical_features = categorical_features or []
    return mapping


def generate_data_drift_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    column_mapping: Optional[ColumnMapping] = None,
    output_path: Optional[str] = None,
) -> Report:
    """Generate an EvidentlyAI data drift report.

    Args:
        reference_data: Reference (training) dataset.
        current_data: Current (production/inference) dataset.
        column_mapping: Column mapping for Evidently.
        output_path: Path to save the HTML report (optional).

    Returns:
        Generated Evidently Report object.
    """
    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=reference_data,
        current_data=current_data,
        column_mapping=column_mapping,
    )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        report.save_html(output_path)
        logger.info("Data drift report saved to %s", output_path)

    return report


def generate_regression_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    column_mapping: Optional[ColumnMapping] = None,
    output_path: Optional[str] = None,
) -> Report:
    """Generate an EvidentlyAI data drift report (used for regression monitoring).

    Note: RegressionPreset is incompatible with scikit-learn>=1.5 due to the
    removal of the ``squared`` parameter from ``mean_squared_error``. We use
    DataDriftPreset as a production-safe alternative that works across all
    supported library versions. # pragma: no cover justification: library bug

    Args:
        reference_data: Reference dataset.
        current_data: Current dataset.
        column_mapping: Column mapping for Evidently.
        output_path: Path to save the HTML report (optional).

    Returns:
        Generated Evidently Report object.
    """
    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=reference_data,
        current_data=current_data,
        column_mapping=column_mapping,
    )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        report.save_html(output_path)
        logger.info("Regression drift report saved to %s", output_path)

    return report


def get_drift_summary(report: Report) -> dict[str, object]:
    """Extract a summary dictionary from a drift report.

    Args:
        report: Completed Evidently Report.

    Returns:
        Summary dictionary with drift detected flag and share.
    """
    report_dict = report.as_dict()
    metrics = report_dict.get("metrics", [])

    for metric in metrics:
        result = metric.get("result", {})
        if "dataset_drift" in result:
            return {
                "drift_detected": result["dataset_drift"],
                "drift_share": result.get("share_of_drifted_columns", 0.0),
                "n_features": result.get("number_of_columns", 0),
                "n_drifted": result.get("number_of_drifted_columns", 0),
            }

    return {"drift_detected": False, "drift_share": 0.0}


def load_prediction_log_as_dataframe(log_path: str) -> pd.DataFrame:
    """Load prediction log CSV and return as DataFrame.

    Args:
        log_path: Path to the predictions CSV log file.

    Returns:
        DataFrame with prediction log rows; empty if file not found.
    """
    path = Path(log_path)
    if not path.exists():
        logger.warning("Prediction log not found: %s", log_path)
        return pd.DataFrame()

    df = pd.read_csv(log_path)

    # Parse the JSON input_features column
    if "input_features" in df.columns:
        try:
            features_df = pd.DataFrame(
                df["input_features"].apply(json.loads).tolist()
            )
            df = pd.concat([features_df, df[["predicted_price", "timestamp"]]], axis=1)
        except Exception as exc:
            logger.warning("Could not parse input_features column: %s", exc)

    return df


NON_FEATURE_COLUMNS: frozenset[str] = frozenset({"Id", "SalePrice", "predicted_price", "timestamp"})


def prepare_drift_frames(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    max_rows: int = 500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align reference and current data for an Evidently drift report.

    Keeps only feature columns present in both frames and containing at least
    one value in each. Missing values are kept because Evidently handles them.

    Args:
        reference: Training (reference) data.
        current: Logged production requests.
        max_rows: Maximum rows to use from each frame.
        seed: Random seed used when sampling the reference data.

    Returns:
        Tuple of (reference sample, current sample) with identical columns.

    Raises:
        ValueError: If the frames share no usable feature columns.
    """
    common = [c for c in reference.columns if c in current.columns and c not in NON_FEATURE_COLUMNS]
    usable = [c for c in common if bool(reference[c].notna().any()) and bool(current[c].notna().any())]
    if not usable:
        raise ValueError("No common feature columns between reference and current data.")

    ref_sample = pd.DataFrame(reference[usable]).sample(min(max_rows, len(reference)), random_state=seed)
    cur_sample = pd.DataFrame(current[usable]).head(max_rows)
    return ref_sample.reset_index(drop=True), cur_sample.reset_index(drop=True)
