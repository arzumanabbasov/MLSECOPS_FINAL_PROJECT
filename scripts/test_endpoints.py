"""Quick test of live API endpoints — saves results to screenshots folder."""

import json
import sys
from pathlib import Path

import requests

BASE_URL = "http://127.0.0.1:8000"
OUTPUT_DIR = Path("screenshots")
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLE_HOUSE = {
    "MSSubClass": 60, "MSZoning": "RL", "LotFrontage": 65.0, "LotArea": 8450,
    "Street": "Pave", "LotShape": "Reg", "LandContour": "Lvl",
    "Utilities": "AllPub", "LotConfig": "Inside", "LandSlope": "Gtl",
    "Neighborhood": "CollgCr", "Condition1": "Norm", "Condition2": "Norm",
    "BldgType": "1Fam", "HouseStyle": "2Story", "OverallQual": 7,
    "OverallCond": 5, "YearBuilt": 2003, "YearRemodAdd": 2003,
    "RoofStyle": "Gable", "RoofMatl": "CompShg", "Exterior1st": "VinylSd",
    "Exterior2nd": "VinylSd", "MasVnrType": "BrkFace", "MasVnrArea": 196.0,
    "ExterQual": "Gd", "ExterCond": "TA", "Foundation": "PConc",
    "BsmtQual": "Gd", "BsmtCond": "TA", "BsmtExposure": "No",
    "BsmtFinType1": "GLQ", "BsmtFinSF1": 706.0, "BsmtFinType2": "Unf",
    "BsmtFinSF2": 0.0, "BsmtUnfSF": 150.0, "TotalBsmtSF": 856.0,
    "Heating": "GasA", "HeatingQC": "Ex", "CentralAir": "Y",
    "Electrical": "SBrkr", "1stFlrSF": 856, "2ndFlrSF": 854,
    "LowQualFinSF": 0, "GrLivArea": 1710, "BsmtFullBath": 1.0,
    "BsmtHalfBath": 0.0, "FullBath": 2, "HalfBath": 1,
    "BedroomAbvGr": 3, "KitchenAbvGr": 1, "KitchenQual": "Gd",
    "TotRmsAbvGrd": 8, "Functional": "Typ", "Fireplaces": 0,
    "FireplaceQu": "None", "GarageType": "Attchd", "GarageYrBlt": 2003.0,
    "GarageFinish": "RFn", "GarageCars": 2.0, "GarageArea": 548.0,
    "GarageQual": "TA", "GarageCond": "TA", "PavedDrive": "Y",
    "WoodDeckSF": 0, "OpenPorchSF": 61, "EnclosedPorch": 0,
    "3SsnPorch": 0, "ScreenPorch": 0, "PoolArea": 0, "PoolQC": "None",
    "Fence": "None", "MiscFeature": "None", "MiscVal": 0,
    "MoSold": 2, "YrSold": 2008, "SaleType": "WD",
    "SaleCondition": "Normal",
}


def run_tests() -> None:
    """Execute health and predict tests and save results."""
    results = {}

    # --- Health ---
    r = requests.get(f"{BASE_URL}/health", timeout=10)
    results["health"] = {"status_code": r.status_code, "body": r.json()}
    print(f"[health]  {r.status_code} -> {r.json()}")

    # --- Predict ---
    r = requests.post(
        f"{BASE_URL}/predict",
        json={"instances": [SAMPLE_HOUSE]},
        timeout=30,
    )
    results["predict"] = {"status_code": r.status_code, "body": r.json()}
    if r.status_code == 200:
        price = r.json()["predictions"][0]
        print(f"[predict] {r.status_code} -> Predicted SalePrice: ${price:,.0f}")
    else:
        print(f"[predict] {r.status_code} -> {r.text}")

    # Save full results as JSON (simulate screenshot artifact)
    out = OUTPUT_DIR / "api_test_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nFull results saved to {out}")
    print("Open http://127.0.0.1:8000/docs for Swagger UI screenshot")


if __name__ == "__main__":
    run_tests()
