"""Tests for the FastAPI endpoints."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import StandardScaler

os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///test_mlruns.db"
os.environ["LOGS_DIR"] = "test_logs"

SAMPLE_INSTANCE = {
    "MSSubClass": 60,
    "MSZoning": "RL",
    "LotFrontage": 65.0,
    "LotArea": 8450,
    "Street": "Pave",
    "LotShape": "Reg",
    "LandContour": "Lvl",
    "Utilities": "AllPub",
    "LotConfig": "Inside",
    "LandSlope": "Gtl",
    "Neighborhood": "CollgCr",
    "Condition1": "Norm",
    "Condition2": "Norm",
    "BldgType": "1Fam",
    "HouseStyle": "2Story",
    "OverallQual": 7,
    "OverallCond": 5,
    "YearBuilt": 2003,
    "YearRemodAdd": 2003,
    "RoofStyle": "Gable",
    "RoofMatl": "CompShg",
    "Exterior1st": "VinylSd",
    "Exterior2nd": "VinylSd",
    "MasVnrType": "BrkFace",
    "MasVnrArea": 196.0,
    "ExterQual": "Gd",
    "ExterCond": "TA",
    "Foundation": "PConc",
    "BsmtQual": "Gd",
    "BsmtCond": "TA",
    "BsmtExposure": "No",
    "BsmtFinType1": "GLQ",
    "BsmtFinSF1": 706.0,
    "BsmtFinType2": "Unf",
    "BsmtFinSF2": 0.0,
    "BsmtUnfSF": 150.0,
    "TotalBsmtSF": 856.0,
    "Heating": "GasA",
    "HeatingQC": "Ex",
    "CentralAir": "Y",
    "Electrical": "SBrkr",
    "1stFlrSF": 856,
    "2ndFlrSF": 854,
    "LowQualFinSF": 0,
    "GrLivArea": 1710,
    "BsmtFullBath": 1.0,
    "BsmtHalfBath": 0.0,
    "FullBath": 2,
    "HalfBath": 1,
    "BedroomAbvGr": 3,
    "KitchenAbvGr": 1,
    "KitchenQual": "Gd",
    "TotRmsAbvGrd": 8,
    "Functional": "Typ",
    "Fireplaces": 0,
    "GarageType": "Attchd",
    "GarageYrBlt": 2003.0,
    "GarageFinish": "RFn",
    "GarageCars": 2.0,
    "GarageArea": 548.0,
    "GarageQual": "TA",
    "GarageCond": "TA",
    "PavedDrive": "Y",
    "WoodDeckSF": 0,
    "OpenPorchSF": 61,
    "EnclosedPorch": 0,
    "3SsnPorch": 0,
    "ScreenPorch": 0,
    "PoolArea": 0,
    "MiscVal": 0,
    "MoSold": 2,
    "YrSold": 2008,
    "SaleType": "WD",
    "SaleCondition": "Normal",
}


@pytest.fixture()
def client_with_model() -> TestClient:
    """Create TestClient with a loaded model mock.

    Patches make_prediction to avoid running the real preprocessing pipeline.
    """
    from src.api import app as app_module
    from src.api.app import app

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([11.5])

    app_module._model_state.update({  # type: ignore[attr-defined]
        "model": mock_model,
        "encoders": {},
        "scaler": StandardScaler().fit(np.zeros((5, 5))),
        "feature_names": list(SAMPLE_INSTANCE.keys()),
        "model_version": "1",
    })

    with patch(
        "src.api.app.make_prediction",
        return_value=pd.Series([208500.0]),
    ):
        yield TestClient(app)


@pytest.fixture()
def client_no_model() -> TestClient:
    """Create TestClient without any loaded model."""
    from src.api import app as app_module
    from src.api.app import app

    app_module._model_state.update({  # type: ignore[attr-defined]
        "model": None,
        "encoders": None,
        "scaler": None,
        "feature_names": None,
        "model_version": None,
    })

    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client_with_model: TestClient):
        resp = client_with_model.get("/health")
        assert resp.status_code == 200

    def test_health_model_loaded(self, client_with_model: TestClient):
        resp = client_with_model.get("/health")
        data = resp.json()
        assert data["model_loaded"] is True
        assert data["status"] == "ok"

    def test_health_model_not_loaded(self, client_no_model: TestClient):
        resp = client_no_model.get("/health")
        data = resp.json()
        assert data["model_loaded"] is False


class TestPredictEndpoint:
    def test_predict_returns_200(self, client_with_model: TestClient):
        resp = client_with_model.post(
            "/predict",
            json={"instances": [SAMPLE_INSTANCE]},
        )
        assert resp.status_code == 200

    def test_predict_returns_predictions(self, client_with_model: TestClient):
        resp = client_with_model.post(
            "/predict",
            json={"instances": [SAMPLE_INSTANCE]},
        )
        data = resp.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 1
        assert isinstance(data["predictions"][0], float)
        assert data["count"] == 1
        assert data["predictions"][0] > 0

    def test_predict_no_model_returns_503(self, client_no_model: TestClient):
        resp = client_no_model.post(
            "/predict",
            json={"instances": [SAMPLE_INSTANCE]},
        )
        assert resp.status_code == 503

    def test_predict_empty_instances_returns_422(self, client_with_model: TestClient):
        resp = client_with_model.post(
            "/predict",
            json={"instances": []},
        )
        assert resp.status_code == 422

    def test_predict_invalid_body_returns_422(self, client_with_model: TestClient):
        resp = client_with_model.post(
            "/predict",
            json={"wrong_key": []},
        )
        assert resp.status_code == 422

    def test_predict_multiple_instances(self, client_with_model: TestClient):
        with patch(
            "src.api.app.make_prediction",
            return_value=pd.Series([208500.0, 320000.0, 185000.0]),
        ):
            resp = client_with_model.post(
                "/predict",
                json={"instances": [SAMPLE_INSTANCE, SAMPLE_INSTANCE, SAMPLE_INSTANCE]},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 3
        assert len(data["predictions"]) == 3


class TestTrainEndpoint:
    def test_train_returns_200(self, tmp_path, sample_raw_df, client_with_model: TestClient):
        data_path = tmp_path / "train.csv"
        sample_raw_df.to_csv(str(data_path), index=False)

        with patch("src.api.app.train_model") as mock_train, \
                patch("src.api.app.load_latest_model") as mock_load:
            mock_train.return_value = {
                "run_id": "abc123",
                "metrics": {"rmse": 25000.0, "mae": 15000.0, "r2": 0.85, "rmsle": 0.12},
                "cv_rmsle": 0.14,
                "model_uri": "models:/house-prices-model/1",
                "encoders_path": "artifacts/encoders.pkl",
                "scaler_path": "artifacts/scaler.pkl",
                "feature_names_path": "artifacts/feature_names.pkl",
            }
            mock_load.return_value = (MagicMock(), {}, MagicMock(), [])

            resp = client_with_model.post(
                "/train",
                json={
                    "data_path": str(data_path),
                    "n_estimators": 10,
                    "learning_rate": 0.1,
                    "max_depth": 2,
                    "min_samples_leaf": 2,
                    "test_size": 0.2,
                    "experiment_name": "test",
                },
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"] == "abc123"
        assert "metrics" in data

    def test_train_missing_data_returns_404(self, client_with_model: TestClient):
        with patch("src.api.app.train_model") as mock_train:
            mock_train.side_effect = FileNotFoundError("File not found")

            resp = client_with_model.post(
                "/train",
                json={"data_path": "/nonexistent/train.csv"},
            )

        assert resp.status_code == 404

    def test_train_server_error_returns_500(self, client_with_model: TestClient):
        with patch("src.api.app.train_model") as mock_train:
            mock_train.side_effect = RuntimeError("unexpected error")

            resp = client_with_model.post(
                "/train",
                json={"data_path": "data/raw/train.csv"},
            )

        assert resp.status_code == 500


class TestRootEndpoint:
    def test_root_returns_200(self, client_with_model: TestClient):
        resp = client_with_model.get("/")
        assert resp.status_code == 200
        assert "message" in resp.json()
