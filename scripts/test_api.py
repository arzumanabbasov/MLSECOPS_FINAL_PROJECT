"""Integration test script for the REST API (run against a live server).

Usage:
    python scripts/test_api.py --url http://localhost:8000
"""

import argparse
import json
import sys

import requests

SAMPLE_HOUSE = {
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


def test_health(base_url: str) -> None:
    """Test the /health endpoint."""
    resp = requests.get(f"{base_url}/health", timeout=10)
    assert resp.status_code == 200, f"Health check failed: {resp.status_code}"
    data = resp.json()
    assert data["status"] == "ok"
    print(f"  ✅ /health → {json.dumps(data, indent=2)}")


def test_train(base_url: str) -> None:
    """Test the /train endpoint."""
    payload = {
        "data_path": "data/raw/train.csv",
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "min_samples_leaf": 10,
        "test_size": 0.2,
        "experiment_name": "api-integration-test",
    }
    print("  ⏳ Training... (may take 30–90 seconds)")
    resp = requests.post(f"{base_url}/train", json=payload, timeout=300)
    assert resp.status_code == 200, f"Train failed: {resp.status_code} {resp.text}"
    data = resp.json()
    assert "run_id" in data
    assert "metrics" in data
    print(f"  ✅ /train → run_id={data['run_id']}, metrics={data['metrics']}")


def test_predict(base_url: str) -> None:
    """Test the /predict endpoint."""
    payload = {"instances": [SAMPLE_HOUSE]}
    resp = requests.post(f"{base_url}/predict", json=payload, timeout=30)
    assert resp.status_code == 200, f"Predict failed: {resp.status_code} {resp.text}"
    data = resp.json()
    assert len(data["predictions"]) == 1
    price = data["predictions"][0]
    assert price > 0, "Predicted price must be positive"
    print(f"  ✅ /predict → Predicted SalePrice: ${price:,.0f}")


def main() -> None:
    """Run all API integration tests."""
    parser = argparse.ArgumentParser(description="API integration tests")
    parser.add_argument(
        "--url", default="http://localhost:8000",
        help="Base URL of the API (default: http://localhost:8000)"
    )
    args = parser.parse_args()
    base_url = args.url.rstrip("/")

    print(f"\n🧪 Running API tests against {base_url}\n")

    try:
        print("1. Testing /health")
        test_health(base_url)

        print("2. Testing /train")
        test_train(base_url)

        print("3. Testing /predict")
        test_predict(base_url)

        print("\n✅ All tests passed!")
    except AssertionError as exc:
        print(f"\n❌ Test failed: {exc}")
        sys.exit(1)
    except requests.exceptions.ConnectionError:
        print(f"\n❌ Cannot connect to {base_url}. Is the server running?")
        sys.exit(1)


if __name__ == "__main__":
    main()
