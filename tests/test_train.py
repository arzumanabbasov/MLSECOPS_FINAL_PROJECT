"""Tests for src.model.train and src.model.predict."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from src.model.predict import make_prediction, prepare_inference_features
from src.model.train import (
    compute_metrics,
    get_default_model_params,
    get_feature_importance,
    train_model,
)


class TestComputeMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([100000.0, 200000.0, 300000.0])
        metrics = compute_metrics(y_true, y_true)
        assert metrics["rmse"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["mae"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["r2"] == pytest.approx(1.0, abs=1e-6)

    def test_imperfect_predictions(self):
        y_true = np.array([100000.0, 200000.0, 300000.0])
        y_pred = np.array([110000.0, 190000.0, 320000.0])
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["rmse"] > 0
        assert metrics["mae"] > 0
        assert metrics["r2"] < 1.0
        assert 0 < metrics["rmsle"] < 1

    def test_rmsle_negative_preds_clamped(self):
        y_true = np.array([100000.0, 200000.0])
        y_pred = np.array([-5.0, 200000.0])
        metrics = compute_metrics(y_true, y_pred)
        assert np.isfinite(metrics["rmsle"])


class TestDefaultParams:
    def test_params_present(self):
        params = get_default_model_params()
        assert params["n_estimators"] == 500
        assert params["learning_rate"] == 0.05
        assert params["random_state"] == 42


class TestTrainModel:
    def test_train_small_model(self, tmp_path, sample_raw_df):
        data_path = tmp_path / "train.csv"
        sample_raw_df.to_csv(str(data_path), index=False)

        result = train_model(
            data_path=str(data_path),
            model_params={
                "n_estimators": 10,
                "learning_rate": 0.1,
                "max_depth": 2,
                "min_samples_leaf": 2,
                "max_features": 0.8,
                "loss": "huber",
                "random_state": 42,
            },
            test_size=0.2,
            experiment_name="test-experiment",
            register_model=False,
        )

        assert "run_id" in result
        assert "metrics" in result
        assert "model_uri" in result
        for m in ["rmse", "mae", "r2", "rmsle"]:
            assert m in result["metrics"]
            assert np.isfinite(result["metrics"][m])

    def test_train_missing_data_raises(self, tmp_path):
        with pytest.raises((FileNotFoundError, RuntimeError)):
            train_model(
                data_path=str(tmp_path / "nonexistent.csv"),
                experiment_name="test-experiment",
                register_model=False,
            )


class TestFeatureImportance:
    def test_feature_importance(self):
        rng = np.random.default_rng(42)
        X = rng.random((100, 5))
        y = X[:, 0] * 10 + rng.random(100)

        model = GradientBoostingRegressor(n_estimators=10, random_state=42)
        model.fit(X, y)

        names = [f"f{i}" for i in range(5)]
        imp = get_feature_importance(model, names, top_n=5)

        assert len(imp) == 5
        assert list(imp.columns) == ["feature", "importance"]
        # First feature should be most important
        assert imp.iloc[0]["feature"] == "f0"

    def test_top_n_limits_output(self):
        model = MagicMock()
        model.feature_importances_ = np.ones(20) / 20
        names = [f"f{i}" for i in range(20)]
        imp = get_feature_importance(model, names, top_n=5)
        assert len(imp) == 5

    def test_no_feature_importance_raises(self):
        model = MagicMock(spec=[])  # empty model
        with pytest.raises(AttributeError):
            get_feature_importance(model, ["a"])


class TestPrepareInferenceFeatures:
    def test_prepare_matches_training_pipeline(
        self, sample_raw_df, sample_inference_df
    ):
        from src.data.preprocessing import preprocess

        _, encoders, scaler = preprocess(sample_raw_df, fit=True)

        df_prep = prepare_inference_features(
            sample_inference_df,
            encoders=encoders,
            scaler=scaler,
            feature_names=[],  # empty means no alignment
        )
        assert df_prep.shape[0] == len(sample_inference_df)

    def test_prepare_aligns_missing_columns(
        self, sample_raw_df, sample_inference_df
    ):
        from src.data.preprocessing import preprocess

        _, encoders, scaler = preprocess(sample_raw_df, fit=True)

        df_prep = prepare_inference_features(
            sample_inference_df,
            encoders=encoders,
            scaler=scaler,
            feature_names=["GrLivArea", "OverallQual", "FakeColumn"],
        )
        assert "FakeColumn" in df_prep.columns
        assert (df_prep["FakeColumn"] == 0.0).all()


class TestMakePrediction:
    def test_make_prediction_returns_prices(
        self, sample_raw_df, sample_inference_df, mock_model
    ):
        from src.data.preprocessing import preprocess

        _, encoders, scaler = preprocess(sample_raw_df, fit=True)
        feature_names = sample_inference_df.columns.tolist()

        preds = make_prediction(
            model=mock_model,
            df_raw=sample_inference_df,
            encoders=encoders,
            scaler=scaler,
            feature_names=feature_names,
        )

        assert len(preds) == len(sample_inference_df)
        assert (preds > 0).all()  # expm1 of ~11.5-12 is positive
