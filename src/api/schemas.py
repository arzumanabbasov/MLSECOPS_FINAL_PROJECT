"""Pydantic schemas for API request and response validation."""

from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class TrainRequest(BaseModel):
    """Request schema for the /train endpoint."""

    data_path: str = Field(
        default="data/raw/train.csv",
        description="Path to training CSV file.",
    )
    n_estimators: int = Field(default=500, ge=10, le=5000, description="Number of trees.")
    learning_rate: float = Field(default=0.05, gt=0.0, le=1.0, description="Learning rate.")
    max_depth: int = Field(default=4, ge=1, le=20, description="Max tree depth.")
    min_samples_leaf: int = Field(default=15, ge=1, description="Min samples per leaf.")
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0, description="Validation split size.")
    experiment_name: str = Field(
        default="house-prices",
        description="MLflow experiment name.",
    )

    model_config = {"json_schema_extra": {
        "example": {
            "data_path": "data/raw/train.csv",
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_samples_leaf": 15,
            "test_size": 0.2,
            "experiment_name": "house-prices",
        }
    }}


class TrainResponse(BaseModel):
    """Response schema for the /train endpoint."""

    run_id: str = Field(description="MLflow run ID.")
    metrics: dict[str, float] = Field(description="Validation metrics.")
    cv_rmsle: float = Field(description="Cross-validated RMSLE.")
    model_uri: str = Field(description="MLflow model URI.")
    message: str = Field(default="Training completed successfully.")


class PredictRequest(BaseModel):
    """Request schema for the /predict endpoint.

    Each feature dictionary represents one house.
    """

    instances: list[dict[str, Any]] = Field(
        description="List of feature dictionaries, one per house.",
        min_length=1,
    )

    @field_validator("instances")
    @classmethod
    def validate_instances(
        cls, v: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Ensure at least one instance is provided."""
        if not v:
            raise ValueError("At least one instance is required.")
        return v

    model_config = {"json_schema_extra": {
        "example": {
            "instances": [
                {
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
            ]
        }
    }}


class PredictResponse(BaseModel):
    """Response schema for the /predict endpoint."""

    predictions: list[float] = Field(description="Predicted house prices.")
    count: int = Field(description="Number of predictions returned.")
    model_version: Optional[str] = Field(
        default=None, description="Model version used."
    )


class HealthResponse(BaseModel):
    """Response schema for the /health endpoint."""

    status: str = Field(description="Service status.")
    model_loaded: bool = Field(description="Whether a model is loaded.")
    version: str = Field(default="1.0.0", description="API version.")
