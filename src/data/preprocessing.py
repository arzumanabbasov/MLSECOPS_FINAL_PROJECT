"""Data preprocessing module for House Prices dataset."""

import logging
import math
from pathlib import Path
from typing import Any, Optional, Tuple, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


# Numerical features used in the model
NUMERICAL_FEATURES: list[str] = [
    "LotFrontage", "LotArea", "OverallQual", "OverallCond",
    "YearBuilt", "YearRemodAdd", "MasVnrArea", "BsmtFinSF1",
    "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
    "2ndFlrSF", "LowQualFinSF", "GrLivArea", "BsmtFullBath",
    "BsmtHalfBath", "FullBath", "HalfBath", "BedroomAbvGr",
    "KitchenAbvGr", "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt",
    "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
    "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea",
    "MiscVal", "MoSold", "YrSold",
]

# Categorical features used in the model
CATEGORICAL_FEATURES: list[str] = [
    "MSZoning", "Street", "LotShape", "LandContour", "Utilities",
    "LotConfig", "LandSlope", "Neighborhood", "Condition1",
    "Condition2", "BldgType", "HouseStyle", "RoofStyle", "RoofMatl",
    "Exterior1st", "Exterior2nd", "MasVnrType", "ExterQual",
    "ExterCond", "Foundation", "BsmtQual", "BsmtCond",
    "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "Heating",
    "HeatingQC", "CentralAir", "Electrical", "KitchenQual",
    "Functional", "FireplaceQu", "GarageType", "GarageFinish",
    "GarageQual", "GarageCond", "PavedDrive", "SaleType",
    "SaleCondition",
]

TARGET_COLUMN: str = "SalePrice"


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV data from the given filepath.

    Args:
        filepath: Path to the CSV file.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    df = pd.read_csv(filepath)
    if df.empty:
        raise ValueError(f"Data file is empty: {filepath}")

    logger.info("Loaded %d rows from %s", len(df), filepath)
    return df


def _median_or_zero(series: pd.Series) -> float:
    """Return the median of a series, or 0.0 when it is entirely NaN.

    Args:
        series: Numeric series.

    Returns:
        Median value as float, 0.0 if undefined.
    """
    median = float(series.median())
    return 0.0 if math.isnan(median) else median


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in the DataFrame.

    Args:
        df: Input DataFrame with potential missing values.

    Returns:
        DataFrame with missing values handled.
    """
    df = df.copy()

    # Fill categorical NAs with 'None' (meaning absence of feature)
    categorical_none_cols = [
        "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
        "BsmtFinType2", "MasVnrType",
    ]
    for col in categorical_none_cols:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    # Fill numerical NAs with 0 (meaning absence of feature)
    numerical_zero_cols = [
        "GarageYrBlt", "GarageArea", "GarageCars",
        "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
        "BsmtFullBath", "BsmtHalfBath", "MasVnrArea",
    ]
    for col in numerical_zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # LotFrontage: use neighborhood median, with global median fallback
    if "LotFrontage" in df.columns:
        if "Neighborhood" in df.columns:
            neighborhood_median = cast(
                pd.Series, df.groupby("Neighborhood")["LotFrontage"].transform("median")
            )
            df["LotFrontage"] = df["LotFrontage"].fillna(neighborhood_median)
        # Final fallback: global median (or 0 if entire column is NaN)
        lot_frontage = cast(pd.Series, df["LotFrontage"])
        df["LotFrontage"] = lot_frontage.fillna(_median_or_zero(lot_frontage))

    # Fill remaining categoricals with mode
    for col in df.select_dtypes(include=["object"]).columns:
        mode_vals = df[col].mode()
        fallback = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "Unknown"
        df[col] = df[col].fillna(fallback)

    # Fill remaining numericals with median (0 when entire column is NaN)
    for col in df.select_dtypes(include=["number"]).columns:
        column = cast(pd.Series, df[col])
        df[col] = column.fillna(_median_or_zero(column))

    logger.info("Missing values handled.")
    return df


def encode_categorical_features(
    df: pd.DataFrame,
    encoders: Optional[dict[str, LabelEncoder]] = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Encode categorical features using label encoding.

    Args:
        df: Input DataFrame.
        encoders: Pre-fitted encoders (used during prediction).
        fit: Whether to fit new encoders (True for training).

    Returns:
        Tuple of (encoded DataFrame, encoder dictionary).
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    for col in categorical_cols:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            if col in encoders:
                le = encoders[col]
                # Handle unseen labels: map them to the first known class
                known_classes = [str(c) for c in cast(NDArray[Any], le.classes_).tolist()]
                as_str = df[col].astype(str)
                df[col] = le.transform(as_str.where(as_str.isin(known_classes), known_classes[0]))
            else:
                df[col] = 0  # fallback for unknown columns

    logger.info("Categorical features encoded: %d columns", len(categorical_cols))
    return df, encoders


def scale_features(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit: bool = True,
    feature_cols: Optional[list[str]] = None,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """Scale numerical features using StandardScaler.

    Args:
        df: Input DataFrame.
        scaler: Pre-fitted scaler (used during prediction).
        fit: Whether to fit a new scaler (True for training).
        feature_cols: Columns to scale; defaults to all numerical.

    Returns:
        Tuple of (scaled DataFrame, fitted scaler).
    """
    df = df.copy()

    cols: list[str] = (
        feature_cols
        if feature_cols is not None
        else [str(c) for c in df.select_dtypes(include=["number"]).columns]
    )

    if scaler is None:
        scaler = StandardScaler()

    if fit:
        df[cols] = scaler.fit_transform(df[cols])
    else:
        df[cols] = scaler.transform(df[cols])

    logger.info("Features scaled: %d columns", len(cols))
    return df, scaler


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add feature-engineered columns.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with new engineered features.
    """
    df = df.copy()

    # Total square footage
    sf_cols = ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]
    available = [c for c in sf_cols if c in df.columns]
    if available:
        df["TotalSF"] = df[available].sum(axis=1)

    # Total bathrooms
    bath_cols = {
        "FullBath": 1.0, "HalfBath": 0.5,
        "BsmtFullBath": 1.0, "BsmtHalfBath": 0.5,
    }
    df["TotalBath"] = sum(
        df[col] * mult for col, mult in bath_cols.items() if col in df.columns
    )

    # House age at time of sale
    if "YrSold" in df.columns and "YearBuilt" in df.columns:
        df["HouseAge"] = df["YrSold"] - df["YearBuilt"]

    # Years since remodel
    if "YrSold" in df.columns and "YearRemodAdd" in df.columns:
        df["YearsSinceRemod"] = df["YrSold"] - df["YearRemodAdd"]

    # Has pool, garage, basement flags
    if "PoolArea" in df.columns:
        df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    if "GarageArea" in df.columns:
        df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    if "TotalBsmtSF" in df.columns:
        df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)

    logger.info("Feature engineering complete.")
    return df


def preprocess(
    df: pd.DataFrame,
    encoders: Optional[dict[str, LabelEncoder]] = None,
    scaler: Optional[StandardScaler] = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, dict[str, LabelEncoder], StandardScaler]:
    """Full preprocessing pipeline.

    Args:
        df: Raw input DataFrame.
        encoders: Pre-fitted label encoders (for inference).
        scaler: Pre-fitted StandardScaler (for inference).
        fit: Whether to fit transformers (True for training).

    Returns:
        Tuple of (processed DataFrame, encoders, scaler).
    """
    # Drop ID column if present
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    # Handle missing values
    df = handle_missing_values(df)

    # Feature engineering
    df = add_engineered_features(df)

    # Encode categoricals
    # Exclude target from encoding
    target_col = TARGET_COLUMN if TARGET_COLUMN in df.columns else None
    target_series: Optional[pd.Series] = None
    if target_col:
        target_series = cast(pd.Series, df[target_col]).copy()
        df_features = df.drop(columns=[target_col])
    else:
        df_features = df.copy()

    df_features, encoders = encode_categorical_features(
        df_features, encoders=encoders, fit=fit
    )

    # Scale numerical features
    numerical_cols = df_features.select_dtypes(include=["number"]).columns.tolist()
    df_features, scaler = scale_features(
        df_features, scaler=scaler, fit=fit, feature_cols=numerical_cols
    )

    # Re-attach target
    if target_series is not None:
        df_features[TARGET_COLUMN] = target_series.values

    logger.info("Preprocessing complete. Shape: %s", df_features.shape)
    return df_features, encoders, scaler


def split_features_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into features and target.

    Args:
        df: Preprocessed DataFrame containing the target column.

    Returns:
        Tuple of (features DataFrame, target Series).

    Raises:
        ValueError: If target column is not present.
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found in DataFrame."
        )

    X = df.drop(columns=[TARGET_COLUMN])
    y = cast(pd.Series, df[TARGET_COLUMN])
    return X, y


def save_processed_data(
    df: pd.DataFrame,
    output_path: str,
) -> None:
    """Save processed DataFrame to CSV.

    Args:
        df: Processed DataFrame.
        output_path: Destination file path.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved processed data to %s", output_path)


def log_transform_target(y: pd.Series) -> pd.Series:
    """Apply log1p transform to the target variable.

    Args:
        y: Target series (SalePrice).

    Returns:
        Log-transformed target series.
    """
    return pd.Series(np.log1p(y.to_numpy(dtype=float)), index=y.index, name=y.name)


def inverse_log_transform_target(y: NDArray[Any]) -> NDArray[Any]:
    """Reverse log1p transform on predictions.

    Args:
        y: Log-transformed predictions array.

    Returns:
        Original-scale predictions.
    """
    return np.expm1(y)
