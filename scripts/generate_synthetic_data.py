"""Generate a realistic synthetic House Prices dataset for testing.

Generates data/raw/train.csv and data/raw/test.csv that mirror
the Kaggle House Prices column schema.

Usage:
    python scripts/generate_synthetic_data.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
TRAIN_SIZE = 1460
TEST_SIZE = 1459
SEED = 42


def _make_df(n: int, rng: np.random.Generator, include_target: bool) -> pd.DataFrame:
    """Build a synthetic DataFrame with realistic house features."""
    overall_qual = rng.integers(1, 11, size=n)
    gr_liv_area = (rng.normal(1500, 400, size=n)).clip(400, 5000).astype(int)
    year_built = rng.integers(1920, 2010, size=n)
    yr_sold = rng.integers(2006, 2011, size=n)
    total_bsmt = (rng.normal(900, 300, size=n)).clip(0, 3000).astype(int)
    garage_cars = rng.integers(0, 5, size=n)
    garage_area = (garage_cars * 250 + rng.normal(0, 50, size=n)).clip(0, 1500).astype(int)

    data: dict[str, object] = {
        "Id": range(1, n + 1),
        "MSSubClass": rng.choice([20, 30, 40, 45, 50, 60, 70, 80, 85, 90], size=n),
        "MSZoning": rng.choice(["RL", "RM", "FV", "RH", "C (all)"],
                               p=[0.78, 0.12, 0.06, 0.02, 0.02], size=n),
        "LotFrontage": rng.uniform(21, 200, size=n),
        "LotArea": rng.integers(1300, 215245, size=n),
        "Street": rng.choice(["Pave", "Grvl"], p=[0.995, 0.005], size=n),
        "Alley": rng.choice(["None", "Grvl", "Pave"], p=[0.93, 0.04, 0.03], size=n),
        "LotShape": rng.choice(["Reg", "IR1", "IR2", "IR3"],
                               p=[0.63, 0.30, 0.05, 0.02], size=n),
        "LandContour": rng.choice(["Lvl", "Bnk", "HLS", "Low"],
                                  p=[0.90, 0.04, 0.04, 0.02], size=n),
        "Utilities": rng.choice(["AllPub", "NoSeWa"], p=[0.999, 0.001], size=n),
        "LotConfig": rng.choice(["Inside", "Corner", "CulDSac", "FR2", "FR3"],
                                p=[0.72, 0.17, 0.06, 0.04, 0.01], size=n),
        "LandSlope": rng.choice(["Gtl", "Mod", "Sev"], p=[0.945, 0.044, 0.011], size=n),
        "Neighborhood": rng.choice(
            ["CollgCr", "Veenker", "Crawfor", "NoRidge", "Mitchel",
             "Somerst", "NWAmes", "OldTown", "BrkSide", "Sawyer",
             "NridgHt", "NAmes", "SawyerW", "IDOTRR", "MeadowV",
             "Edwards", "Timber", "Gilbert", "StoneBr", "ClearCr"],
            size=n
        ),
        "Condition1": rng.choice(
            ["Norm", "Feedr", "PosN", "Artery", "RRAe", "RRNn", "RRAn", "PosA", "RRNe"],
            p=[0.86, 0.06, 0.02, 0.02, 0.01, 0.01, 0.01, 0.005, 0.005],
            size=n
        ),
        "Condition2": rng.choice(["Norm", "Feedr", "Artery"], p=[0.98, 0.01, 0.01], size=n),
        "BldgType": rng.choice(["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"],
                               p=[0.84, 0.03, 0.04, 0.07, 0.02], size=n),
        "HouseStyle": rng.choice(
            ["1Story", "2Story", "1.5Fin", "1.5Unf", "SFoyer", "SLvl", "2.5Unf", "2.5Fin"],
            p=[0.47, 0.30, 0.10, 0.01, 0.03, 0.06, 0.02, 0.01],
            size=n
        ),
        "OverallQual": overall_qual,
        "OverallCond": rng.integers(1, 10, size=n),
        "YearBuilt": year_built,
        "YearRemodAdd": np.maximum(year_built, rng.integers(1950, 2011, size=n)),
        "RoofStyle": rng.choice(["Gable", "Hip", "Gambrel", "Mansard", "Flat", "Shed"],
                                p=[0.78, 0.18, 0.01, 0.01, 0.01, 0.01], size=n),
        "RoofMatl": rng.choice(["CompShg", "WdShngl", "Metal", "WdShake", "Membran",
                                 "Tar&Grv", "Roll", "ClyTile"],
                               p=[0.98, 0.01, 0.002, 0.004, 0.001, 0.001, 0.001, 0.001],
                               size=n),
        "Exterior1st": rng.choice(
            ["VinylSd", "MetalSd", "Wd Sdng", "HdBoard", "BrkFace",
             "WdShing", "CemntBd", "Plywood", "AsbShng", "Stucco"],
            size=n
        ),
        "Exterior2nd": rng.choice(
            ["VinylSd", "MetalSd", "Wd Sdng", "HdBoard", "BrkFace",
             "WdShing", "CemntBd", "Plywood", "AsbShng", "Stucco"],
            size=n
        ),
        "MasVnrType": rng.choice(["None", "BrkFace", "Stone", "BrkCmn"],
                                  p=[0.59, 0.30, 0.09, 0.02], size=n),
        "MasVnrArea": rng.uniform(0, 500, size=n),
        "ExterQual": rng.choice(["Ex", "Gd", "TA", "Fa"], p=[0.07, 0.40, 0.50, 0.03], size=n),
        "ExterCond": rng.choice(["Ex", "Gd", "TA", "Fa", "Po"],
                                p=[0.01, 0.10, 0.87, 0.015, 0.005], size=n),
        "Foundation": rng.choice(["PConc", "CBlock", "BrkTil", "Wood", "Slab", "Stone"],
                                 p=[0.44, 0.44, 0.10, 0.005, 0.01, 0.005], size=n),
        "BsmtQual": rng.choice(["None", "Ex", "Gd", "TA", "Fa"],
                               p=[0.025, 0.08, 0.44, 0.44, 0.015], size=n),
        "BsmtCond": rng.choice(["None", "Gd", "TA", "Fa", "Po"],
                               p=[0.025, 0.05, 0.89, 0.03, 0.005], size=n),
        "BsmtExposure": rng.choice(["None", "No", "Mn", "Av", "Gd"],
                                   p=[0.025, 0.59, 0.09, 0.17, 0.125], size=n),
        "BsmtFinType1": rng.choice(["None", "GLQ", "ALQ", "BLQ", "Rec", "LwQ", "Unf"],
                                   p=[0.025, 0.29, 0.10, 0.09, 0.09, 0.08, 0.325], size=n),
        "BsmtFinSF1": rng.uniform(0, 1600, size=n),
        "BsmtFinType2": rng.choice(["None", "Unf", "BLQ", "ALQ", "Rec", "LwQ", "GLQ"],
                                   p=[0.025, 0.86, 0.04, 0.02, 0.03, 0.02, 0.005], size=n),
        "BsmtFinSF2": rng.uniform(0, 1500, size=n),
        "BsmtUnfSF": rng.uniform(0, 2000, size=n),
        "TotalBsmtSF": total_bsmt,
        "Heating": rng.choice(["GasA", "GasW", "Grav", "Wall", "OthW", "Floor"],
                              p=[0.978, 0.01, 0.005, 0.005, 0.001, 0.001], size=n),
        "HeatingQC": rng.choice(["Ex", "Gd", "TA", "Fa", "Po"],
                                p=[0.50, 0.20, 0.25, 0.04, 0.01], size=n),
        "CentralAir": rng.choice(["Y", "N"], p=[0.935, 0.065], size=n),
        "Electrical": rng.choice(["SBrkr", "FuseA", "FuseF", "FuseP", "Mix"],
                                 p=[0.91, 0.07, 0.015, 0.003, 0.002], size=n),
        "1stFlrSF": rng.integers(334, 4692, size=n),
        "2ndFlrSF": rng.integers(0, 2065, size=n),
        "LowQualFinSF": rng.integers(0, 572, size=n),
        "GrLivArea": gr_liv_area,
        "BsmtFullBath": rng.integers(0, 3, size=n),
        "BsmtHalfBath": rng.integers(0, 2, size=n),
        "FullBath": rng.integers(0, 4, size=n),
        "HalfBath": rng.integers(0, 2, size=n),
        "BedroomAbvGr": rng.integers(0, 8, size=n),
        "KitchenAbvGr": rng.integers(0, 3, size=n),
        "KitchenQual": rng.choice(["Ex", "Gd", "TA", "Fa"],
                                  p=[0.07, 0.40, 0.50, 0.03], size=n),
        "TotRmsAbvGrd": rng.integers(2, 15, size=n),
        "Functional": rng.choice(
            ["Typ", "Min1", "Min2", "Mod", "Maj1", "Maj2", "Sev", "Sal"],
            p=[0.93, 0.03, 0.02, 0.01, 0.005, 0.003, 0.001, 0.001],
            size=n
        ),
        "Fireplaces": rng.integers(0, 4, size=n),
        "FireplaceQu": rng.choice(["None", "Ex", "Gd", "TA", "Fa", "Po"],
                                  p=[0.47, 0.03, 0.26, 0.21, 0.02, 0.01], size=n),
        "GarageType": rng.choice(
            ["Attchd", "Detchd", "BuiltIn", "CarPort", "None", "Basment", "2Types"],
            p=[0.60, 0.26, 0.07, 0.009, 0.056, 0.004, 0.001],
            size=n
        ),
        "GarageYrBlt": rng.uniform(1900, 2010, size=n),
        "GarageFinish": rng.choice(["None", "Fin", "RFn", "Unf"],
                                   p=[0.056, 0.31, 0.29, 0.344], size=n),
        "GarageCars": garage_cars,
        "GarageArea": garage_area,
        "GarageQual": rng.choice(["None", "Ex", "Gd", "TA", "Fa", "Po"],
                                  p=[0.056, 0.002, 0.02, 0.91, 0.01, 0.002], size=n),
        "GarageCond": rng.choice(["None", "Ex", "Gd", "TA", "Fa", "Po"],
                                  p=[0.056, 0.002, 0.01, 0.92, 0.01, 0.002], size=n),
        "PavedDrive": rng.choice(["Y", "N", "P"], p=[0.92, 0.06, 0.02], size=n),
        "WoodDeckSF": rng.integers(0, 857, size=n),
        "OpenPorchSF": rng.integers(0, 547, size=n),
        "EnclosedPorch": rng.integers(0, 552, size=n),
        "3SsnPorch": rng.integers(0, 508, size=n),
        "ScreenPorch": rng.integers(0, 480, size=n),
        "PoolArea": rng.integers(0, 738, size=n),
        "PoolQC": rng.choice(["None", "Gd", "Ex", "Fa"], p=[0.996, 0.002, 0.001, 0.001], size=n),
        "Fence": rng.choice(["None", "MnPrv", "GdWo", "GdPrv", "MnWw"],
                            p=[0.81, 0.11, 0.05, 0.02, 0.01], size=n),
        "MiscFeature": rng.choice(["None", "Shed", "Gar2", "Othr", "TenC"],
                                   p=[0.964, 0.03, 0.004, 0.001, 0.001], size=n),
        "MiscVal": rng.integers(0, 15500, size=n),
        "MoSold": rng.integers(1, 13, size=n),
        "YrSold": yr_sold,
        "SaleType": rng.choice(["WD", "New", "COD", "ConLD", "ConLI", "CWD", "Oth"],
                               p=[0.86, 0.08, 0.03, 0.01, 0.005, 0.004, 0.011], size=n),
        "SaleCondition": rng.choice(
            ["Normal", "Abnorml", "Partial", "AdjLand", "Alloca", "Family"],
            p=[0.82, 0.07, 0.09, 0.005, 0.01, 0.005],
            size=n
        ),
    }

    df = pd.DataFrame(data)

    if include_target:
        # Realistic sale price generation
        log_price = (
            10.5
            + 0.08 * (overall_qual - 5)
            + 0.00015 * gr_liv_area
            + 0.00005 * total_bsmt
            + 0.003 * (year_built - 1950)
            + 0.00008 * garage_area
            + rng.normal(0, 0.15, size=n)
        )
        df["SalePrice"] = np.expm1(log_price).round(2)

    return df


def main() -> None:
    """Generate and save synthetic train/test CSV files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    logger.info("Generating synthetic train.csv (%d rows)...", TRAIN_SIZE)
    df_train = _make_df(TRAIN_SIZE, rng, include_target=True)
    df_train.to_csv(RAW_DIR / "train.csv", index=False)
    logger.info("Saved to %s", RAW_DIR / "train.csv")

    logger.info("Generating synthetic test.csv (%d rows)...", TEST_SIZE)
    df_test = _make_df(TEST_SIZE, rng, include_target=False)
    df_test.to_csv(RAW_DIR / "test.csv", index=False)
    logger.info("Saved to %s", RAW_DIR / "test.csv")

    logger.info("Done! Replace these files with the real Kaggle data for production use.")


if __name__ == "__main__":
    main()
