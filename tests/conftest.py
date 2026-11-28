"""Shared pytest fixtures."""

from __future__ import annotations

import os
from typing import Any, Generator
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Set test env vars before importing app
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///test_mlruns.db"
os.environ["LOGS_DIR"] = "test_logs"


@pytest.fixture(scope="session")
def sample_raw_df() -> pd.DataFrame:
    """Return a minimal synthetic house prices DataFrame."""
    n = 50
    rng = np.random.default_rng(42)

    data: dict[str, Any] = {
        "Id": range(1, n + 1),
        "MSSubClass": rng.choice([20, 60, 70, 120], size=n),
        "MSZoning": rng.choice(["RL", "RM", "FV"], size=n),
        "LotFrontage": rng.uniform(50, 100, size=n),
        "LotArea": rng.integers(5000, 15000, size=n),
        "Street": ["Pave"] * n,
        "LotShape": rng.choice(["Reg", "IR1"], size=n),
        "LandContour": ["Lvl"] * n,
        "Utilities": ["AllPub"] * n,
        "LotConfig": ["Inside"] * n,
        "LandSlope": ["Gtl"] * n,
        "Neighborhood": rng.choice(["CollgCr", "Veenker", "NAmes"], size=n),
        "Condition1": ["Norm"] * n,
        "Condition2": ["Norm"] * n,
        "BldgType": ["1Fam"] * n,
        "HouseStyle": rng.choice(["1Story", "2Story"], size=n),
        "OverallQual": rng.integers(3, 10, size=n),
        "OverallCond": rng.integers(3, 9, size=n),
        "YearBuilt": rng.integers(1950, 2010, size=n),
        "YearRemodAdd": rng.integers(1990, 2010, size=n),
        "RoofStyle": ["Gable"] * n,
        "RoofMatl": ["CompShg"] * n,
        "Exterior1st": ["VinylSd"] * n,
        "Exterior2nd": ["VinylSd"] * n,
        "MasVnrType": rng.choice(["None", "BrkFace", "Stone"], size=n),
        "MasVnrArea": rng.uniform(0, 300, size=n),
        "ExterQual": rng.choice(["Gd", "TA", "Ex"], size=n),
        "ExterCond": ["TA"] * n,
        "Foundation": rng.choice(["PConc", "CBlock"], size=n),
        "BsmtQual": rng.choice(["Gd", "TA", "Ex"], size=n),
        "BsmtCond": ["TA"] * n,
        "BsmtExposure": rng.choice(["No", "Gd", "Mn"], size=n),
        "BsmtFinType1": rng.choice(["GLQ", "Unf", "ALQ"], size=n),
        "BsmtFinSF1": rng.uniform(0, 800, size=n),
        "BsmtFinType2": ["Unf"] * n,
        "BsmtFinSF2": rng.uniform(0, 100, size=n),
        "BsmtUnfSF": rng.uniform(0, 300, size=n),
        "TotalBsmtSF": rng.uniform(500, 1200, size=n),
        "Heating": ["GasA"] * n,
        "HeatingQC": rng.choice(["Ex", "Gd", "TA"], size=n),
        "CentralAir": ["Y"] * n,
        "Electrical": ["SBrkr"] * n,
        "1stFlrSF": rng.integers(600, 1500, size=n),
        "2ndFlrSF": rng.integers(0, 1000, size=n),
        "LowQualFinSF": [0] * n,
        "GrLivArea": rng.integers(1000, 2500, size=n),
        "BsmtFullBath": rng.integers(0, 2, size=n),
        "BsmtHalfBath": rng.integers(0, 1, size=n),
        "FullBath": rng.integers(1, 3, size=n),
        "HalfBath": rng.integers(0, 2, size=n),
        "BedroomAbvGr": rng.integers(2, 5, size=n),
        "KitchenAbvGr": [1] * n,
        "KitchenQual": rng.choice(["Gd", "TA", "Ex"], size=n),
        "TotRmsAbvGrd": rng.integers(5, 10, size=n),
        "Functional": ["Typ"] * n,
        "Fireplaces": rng.integers(0, 3, size=n),
        "FireplaceQu": rng.choice(["None", "Gd", "TA"], size=n),
        "GarageType": rng.choice(["Attchd", "Detchd", "None"], size=n),
        "GarageYrBlt": rng.uniform(1980, 2010, size=n),
        "GarageFinish": rng.choice(["RFn", "Fin", "Unf", "None"], size=n),
        "GarageCars": rng.integers(0, 4, size=n),
        "GarageArea": rng.integers(0, 800, size=n),
        "GarageQual": rng.choice(["TA", "Gd", "None"], size=n),
        "GarageCond": rng.choice(["TA", "None"], size=n),
        "PavedDrive": rng.choice(["Y", "N", "P"], size=n),
        "WoodDeckSF": rng.integers(0, 300, size=n),
        "OpenPorchSF": rng.integers(0, 150, size=n),
        "EnclosedPorch": rng.integers(0, 100, size=n),
        "3SsnPorch": [0] * n,
        "ScreenPorch": rng.integers(0, 100, size=n),
        "PoolArea": [0] * n,
        "MiscVal": [0] * n,
        "MoSold": rng.integers(1, 12, size=n),
        "YrSold": rng.integers(2006, 2010, size=n),
        "SaleType": rng.choice(["WD", "New", "COD"], size=n),
        "SaleCondition": rng.choice(["Normal", "Abnorml", "Partial"], size=n),
        "SalePrice": rng.integers(100000, 400000, size=n).astype(float),
    }
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def sample_inference_df(sample_raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return a sample DataFrame without SalePrice for inference testing."""
    return sample_raw_df.drop(columns=["SalePrice"]).head(5)


@pytest.fixture()
def mock_model() -> MagicMock:
    """Return a mock sklearn model."""
    model = MagicMock()
    model.predict = MagicMock(
        return_value=np.array([11.5, 12.0, 11.8, 12.2, 11.9])
    )
    model.feature_importances_ = np.ones(10)
    return model


@pytest.fixture()
def mock_encoders() -> dict[str, LabelEncoder]:
    """Return minimal mock label encoders."""
    return {}


@pytest.fixture()
def mock_scaler() -> StandardScaler:
    """Return a fitted StandardScaler on simple data."""
    scaler = StandardScaler()
    scaler.fit(np.random.default_rng(0).random((50, 5)))
    return scaler


@pytest.fixture()
def api_client(monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    """Return a FastAPI TestClient with the model mocked out."""
    from src.api import app as app_module

    monkeypatch.setattr(
        app_module,
        "_model_state",
        {
            "model": MagicMock(
                predict=MagicMock(return_value=np.array([11.5]))
            ),
            "encoders": {},
            "scaler": StandardScaler().fit(np.zeros((5, 5))),
            "feature_names": ["GrLivArea", "OverallQual", "YearBuilt"],
            "model_version": "1",
        },
    )

    from src.api.app import app
    with TestClient(app) as client:
        yield client


@pytest.fixture(autouse=True)
def isolated_artifacts_dir(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests from overwriting the real ``artifacts/`` directory.

    Training writes encoders, scaler and feature names there; without isolation
    a test run replaces the files that belong to the production model.
    """
    monkeypatch.setattr("src.model.train.ARTIFACTS_DIR", str(tmp_path / "artifacts"))
