"""Tests for src.monitoring.drift."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift import (
    build_column_mapping,
    generate_data_drift_report,
    generate_regression_report,
    get_drift_summary,
    load_prediction_log_as_dataframe,
)


@pytest.fixture()
def drift_reference_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "a": rng.normal(0, 1, 200),
        "b": rng.normal(5, 2, 200),
        "c": rng.choice(["x", "y"], 200),
    })


@pytest.fixture()
def drift_current_same() -> pd.DataFrame:
    rng = np.random.default_rng(43)
    return pd.DataFrame({
        "a": rng.normal(0, 1, 200),
        "b": rng.normal(5, 2, 200),
        "c": rng.choice(["x", "y"], 200),
    })


@pytest.fixture()
def drift_current_shifted() -> pd.DataFrame:
    rng = np.random.default_rng(44)
    return pd.DataFrame({
        "a": rng.normal(10, 1, 200),
        "b": rng.normal(50, 10, 200),
        "c": rng.choice(["z", "w"], 200),
    })


class TestColumnMapping:
    def test_build_mapping_defaults(self):
        mapping = build_column_mapping()
        assert mapping.target == "SalePrice"
        assert mapping.prediction == "prediction"

    def test_build_mapping_custom(self):
        mapping = build_column_mapping(
            target="price",
            prediction=None,
            numerical_features=["a"],
            categorical_features=["b"],
        )
        assert mapping.target == "price"
        assert mapping.prediction is None


class TestDataDriftReport:
    def test_no_drift_detected(self, drift_reference_data, drift_current_same):
        report = generate_data_drift_report(
            reference_data=drift_reference_data,
            current_data=drift_current_same,
        )
        summary = get_drift_summary(report)
        assert summary["drift_detected"] is False

    def test_drift_detected(self, drift_reference_data, drift_current_shifted):
        report = generate_data_drift_report(
            reference_data=drift_reference_data,
            current_data=drift_current_shifted,
        )
        summary = get_drift_summary(report)
        assert summary["drift_detected"] is True

    def test_report_saves_html(self, tmp_path, drift_reference_data, drift_current_same):
        out = str(tmp_path / "reports" / "drift.html")
        generate_data_drift_report(
            reference_data=drift_reference_data,
            current_data=drift_current_same,
            output_path=out,
        )
        assert (tmp_path / "reports" / "drift.html").exists()


class TestRegressionReport:
    def test_regression_report_runs(self):
        rng = np.random.default_rng(42)
        ref = pd.DataFrame({
            "SalePrice": rng.uniform(1e5, 4e5, 200),
            "prediction": rng.uniform(1e5, 4e5, 200),
            "feature1": rng.normal(0, 1, 200),
        })
        cur = ref.copy()
        cur["prediction"] = cur["SalePrice"] * 1.1

        mapping = build_column_mapping(
            target="SalePrice",
            prediction="prediction",
            numerical_features=["feature1"],
        )
        report = generate_regression_report(
            reference_data=ref,
            current_data=cur,
            column_mapping=mapping,
        )
        assert report is not None

    def test_regression_report_saves_html(self, tmp_path):
        rng = np.random.default_rng(42)
        ref = pd.DataFrame({
            "SalePrice": rng.uniform(1e5, 4e5, 100),
            "prediction": rng.uniform(1e5, 4e5, 100),
            "feature1": rng.normal(0, 1, 100),
        })
        cur = ref.copy()

        mapping = build_column_mapping(
            target="SalePrice",
            prediction="prediction",
            numerical_features=["feature1"],
        )
        out = str(tmp_path / "reports" / "regression.html")
        generate_regression_report(
            reference_data=ref,
            current_data=cur,
            column_mapping=mapping,
            output_path=out,
        )
        assert (tmp_path / "reports" / "regression.html").exists()


class TestDriftSummary:
    def test_summary_returns_dict(self, drift_reference_data, drift_current_same):
        report = generate_data_drift_report(
            reference_data=drift_reference_data,
            current_data=drift_current_same,
        )
        summary = get_drift_summary(report)
        assert isinstance(summary, dict)
        assert "drift_detected" in summary
        assert "drift_share" in summary


class TestLoadPredictionLog:
    def test_missing_file_returns_empty(self, tmp_path):
        df = load_prediction_log_as_dataframe(str(tmp_path / "missing.csv"))
        assert df.empty

    def test_valid_log_returns_dataframe(self, tmp_path):
        import json

        rows = [
            {
                "timestamp": "2026-01-01T00:00:00",
                "run_id": "x",
                "instance_index": 0,
                "input_features": json.dumps({"a": 1, "b": "c"}),
                "predicted_price": 100.0,
            }
        ]
        pd.DataFrame(rows).to_csv(
            str(tmp_path / "preds.csv"), index=False
        )

        df = load_prediction_log_as_dataframe(str(tmp_path / "preds.csv"))
        assert not df.empty
        assert "a" in df.columns or "input_features" in df.columns


class TestPrepareDriftFrames:
    def test_keeps_rows_with_missing_values(self):
        from src.monitoring.drift import prepare_drift_frames

        reference = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0],
            "mostly_empty": [None, None, None, "x"],
            "Id": [1, 2, 3, 4],
            "SalePrice": [10, 20, 30, 40],
        })
        current = pd.DataFrame({
            "a": [1.5, 2.5],
            "mostly_empty": [None, "x"],
            "predicted_price": [1.0, 2.0],
        })
        ref, cur = prepare_drift_frames(reference, current)
        assert list(ref.columns) == ["a", "mostly_empty"]
        assert list(cur.columns) == ["a", "mostly_empty"]
        assert len(ref) == 4
        assert len(cur) == 2

    def test_drops_columns_that_are_empty_in_one_frame(self):
        from src.monitoring.drift import prepare_drift_frames

        reference = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]})
        current = pd.DataFrame({"a": [1.0, 2.0], "b": [None, None]})
        ref, cur = prepare_drift_frames(reference, current)
        assert list(ref.columns) == ["a"]
        assert list(cur.columns) == ["a"]

    def test_limits_rows(self):
        from src.monitoring.drift import prepare_drift_frames

        reference = pd.DataFrame({"a": range(100)})
        current = pd.DataFrame({"a": range(100)})
        ref, cur = prepare_drift_frames(reference, current, max_rows=10)
        assert len(ref) == 10
        assert len(cur) == 10

    def test_no_common_columns_raises(self):
        from src.monitoring.drift import prepare_drift_frames

        with pytest.raises(ValueError, match="No common feature columns"):
            prepare_drift_frames(pd.DataFrame({"a": [1]}), pd.DataFrame({"b": [1]}))
