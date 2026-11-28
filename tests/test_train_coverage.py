"""Additional tests to improve coverage on train.py."""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///test_mlruns.db")
os.environ.setdefault("LOGS_DIR", "test_logs")


class TestGetFeatureImportance:
    def test_top_n_less_than_features(self):
        from sklearn.ensemble import GradientBoostingRegressor
        from src.model.train import get_feature_importance

        rng = np.random.default_rng(42)
        X = rng.random((100, 10))
        y = X[:, 0] * 10 + rng.random(100)
        model = GradientBoostingRegressor(n_estimators=5, random_state=42)
        model.fit(X, y)
        names = [f"f{i}" for i in range(10)]
        df = get_feature_importance(model, names, top_n=3)
        assert len(df) == 3
        assert df.iloc[0]["importance"] >= df.iloc[1]["importance"]


class TestTrainModelRegisterFalse:
    def test_train_without_registration(self, tmp_path, sample_raw_df):
        """Train model with register_model=False still returns valid results."""
        from src.model.train import train_model

        data_path = tmp_path / "train.csv"
        sample_raw_df.to_csv(str(data_path), index=False)

        result = train_model(
            data_path=str(data_path),
            model_params={
                "n_estimators": 5,
                "learning_rate": 0.1,
                "max_depth": 2,
                "min_samples_leaf": 2,
                "max_features": 0.8,
                "loss": "huber",
                "random_state": 42,
            },
            test_size=0.2,
            experiment_name="coverage-test",
            register_model=False,
        )
        assert "run_id" in result
        assert isinstance(result["metrics"]["rmse"], float)


class TestPredictCoverage:
    def test_make_prediction_single_row(self, sample_raw_df, sample_inference_df):
        from src.model.predict import make_prediction
        from src.data.preprocessing import preprocess

        _, encoders, scaler = preprocess(sample_raw_df, fit=True)
        feature_names = [
            c for c in sample_inference_df.columns
            if c not in ["Id", "SalePrice"]
        ]

        model = MagicMock()
        model.predict.return_value = np.array([12.0])

        single = sample_inference_df.head(1)
        preds = make_prediction(
            model=model,
            df_raw=single,
            encoders=encoders,
            scaler=scaler,
            feature_names=feature_names,
        )
        assert len(preds) == 1
        assert preds.iloc[0] > 0

    def test_prepare_inference_drops_id(self, sample_raw_df, sample_inference_df):
        from src.model.predict import prepare_inference_features
        from src.data.preprocessing import preprocess

        _, encoders, scaler = preprocess(sample_raw_df, fit=True)

        df = prepare_inference_features(
            sample_inference_df,
            encoders=encoders,
            scaler=scaler,
            feature_names=[],
        )
        assert "Id" not in df.columns


class TestDriftMonitoringCoverage:
    def test_drift_summary_no_metrics(self):
        """get_drift_summary handles empty report gracefully."""
        from src.monitoring.drift import get_drift_summary

        mock_report = MagicMock()
        mock_report.as_dict.return_value = {"metrics": []}
        summary = get_drift_summary(mock_report)
        assert summary["drift_detected"] is False

    def test_load_prediction_log_malformed_json(self, tmp_path):
        """Malformed JSON in input_features is handled gracefully."""
        from src.monitoring.drift import load_prediction_log_as_dataframe

        rows = pd.DataFrame({
            "timestamp": ["2026-01-01"],
            "run_id": ["x"],
            "instance_index": [0],
            "input_features": ["NOT_VALID_JSON"],
            "predicted_price": [100.0],
        })
        path = str(tmp_path / "preds.csv")
        rows.to_csv(path, index=False)

        df = load_prediction_log_as_dataframe(path)
        # Should return the dataframe without raising
        assert not df.empty


class TestRunName:
    def test_run_name_is_used(self, tmp_path, sample_raw_df):
        """A custom run name appears on the MLflow run."""
        import mlflow

        from src.model.train import train_model

        data_path = tmp_path / "train.csv"
        sample_raw_df.to_csv(str(data_path), index=False)

        result = train_model(
            data_path=str(data_path),
            model_params={
                "n_estimators": 5, "learning_rate": 0.1, "max_depth": 2,
                "min_samples_leaf": 2, "max_features": 0.8, "loss": "huber", "random_state": 42,
            },
            experiment_name="run-name-test",
            register_model=False,
            run_name="my-readable-run",
        )
        assert mlflow.get_run(result["run_id"]).info.run_name == "my-readable-run"
