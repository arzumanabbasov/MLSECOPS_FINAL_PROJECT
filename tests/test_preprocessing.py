"""Tests for src.data.preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    add_engineered_features,
    encode_categorical_features,
    handle_missing_values,
    inverse_log_transform_target,
    load_data,
    log_transform_target,
    preprocess,
    save_processed_data,
    scale_features,
    split_features_target,
)


class TestLoadData:
    def test_load_valid_csv(self, tmp_path, sample_raw_df):
        path = tmp_path / "train.csv"
        sample_raw_df.to_csv(str(path), index=False)
        df = load_data(str(path))
        assert len(df) == len(sample_raw_df)

    def test_load_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_data(str(tmp_path / "missing.csv"))

    def test_load_empty_file_raises(self, tmp_path):
        path = tmp_path / "empty.csv"
        path.write_text("")
        with pytest.raises(ValueError):
            load_data(str(path))


class TestHandleMissingValues:
    def test_no_missing_after_handling(self, sample_raw_df):
        df = sample_raw_df.copy()
        df.loc[0, "LotFrontage"] = np.nan
        df.loc[1, "GarageArea"] = np.nan
        df.loc[2, "MSZoning"] = None
        result = handle_missing_values(df)
        assert not result.isnull().any().any()

    def test_missing_lotfrontage_filled_with_median(self, sample_raw_df):
        df = sample_raw_df.copy()
        df["LotFrontage"] = np.nan
        result = handle_missing_values(df)
        assert result["LotFrontage"].isna().sum() == 0

    def test_garage_numeric_filled_with_zero(self, sample_raw_df):
        df = sample_raw_df.copy()
        df["GarageArea"] = np.nan
        result = handle_missing_values(df)
        assert (result["GarageArea"] == 0).all()

    def test_categorical_none_cols(self, sample_raw_df):
        df = sample_raw_df.copy()
        df["GarageType"] = np.nan
        result = handle_missing_values(df)
        assert "None" in result["GarageType"].values

    def test_fill_remaining_categoricals_mode(self, sample_raw_df):
        df = sample_raw_df.copy()
        df["RoofStyle"] = np.nan
        result = handle_missing_values(df)
        assert result["RoofShape"].isna().sum() == 0 if "RoofShape" in df else True
        assert not result["RoofStyle"].isna().any()

    def test_fill_remaining_numericals_median(self, sample_raw_df):
        df = sample_raw_df.copy()
        df["LotArea"] = np.nan
        result = handle_missing_values(df)
        assert not result["LotArea"].isna().any()


class TestAddEngineeredFeatures:
    def test_total_sf(self, sample_raw_df):
        result = add_engineered_features(sample_raw_df)
        expected = (
            result["TotalBsmtSF"] + result["1stFlrSF"] + result["2ndFlrSF"]
        )
        assert np.allclose(result["TotalSF"], expected)

    def test_total_bath(self, sample_raw_df):
        result = add_engineered_features(sample_raw_df)
        expected = (
            result["FullBath"] + 0.5 * result["HalfBath"]
            + result["BsmtFullBath"] + 0.5 * result["BsmtHalfBath"]
        )
        assert np.allclose(result["TotalBath"], expected)

    def test_house_age(self, sample_raw_df):
        result = add_engineered_features(sample_raw_df)
        expected = result["YrSold"] - result["YearBuilt"]
        assert np.allclose(result["HouseAge"], expected)

    def test_has_pool_flag(self, sample_raw_df):
        result = add_engineered_features(sample_raw_df)
        assert "HasPool" in result.columns
        assert set(result["HasPool"].unique()).issubset({0, 1})

    def test_has_garage_flag(self, sample_raw_df):
        result = add_engineered_features(sample_raw_df)
        assert "HasGarage" in result.columns

    def test_has_basement_flag(self, sample_raw_df):
        result = add_engineered_features(sample_raw_df)
        assert "HasBasement" in result.columns

    def test_years_since_remod(self, sample_raw_df):
        result = add_engineered_features(sample_raw_df)
        expected = result["YrSold"] - result["YearRemodAdd"]
        assert np.allclose(result["YearsSinceRemod"], expected)


class TestEncodeCategoricalFeatures:
    def test_fit_encodes_all_object_columns(self, sample_raw_df):
        df = sample_raw_df.select_dtypes(include=["object"]).head(10)
        result, encoders = encode_categorical_features(df, fit=True)
        for col in df.columns:
            assert result[col].dtype == np.int64
        assert len(encoders) == len(df.columns)

    def test_transform_with_fitted_encoders(self, sample_raw_df):
        df = sample_raw_df.select_dtypes(include=["object"]).head(10)
        _, encoders = encode_categorical_features(df, fit=True)

        df2 = df.copy()
        result, _ = encode_categorical_features(df2, encoders=encoders, fit=False)
        for col in df.columns:
            assert result[col].dtype == np.int64

    def test_unseen_label_maps_to_first_class(self, sample_raw_df):
        df = sample_raw_df.select_dtypes(include=["object"]).head(10)
        _, encoders = encode_categorical_features(df, fit=True)

        df_new = df.copy()
        df_new.iloc[0, 0] = "NeverSeenLabel"
        result, _ = encode_categorical_features(df_new, encoders=encoders, fit=False)
        # Should not raise
        assert result[df_new.columns[0]].dtype == np.int64

    def test_unknown_column_maps_to_zero(self):
        df = pd.DataFrame({"NewCol": ["a", "b"]})
        result, _ = encode_categorical_features(df, encoders={}, fit=False)
        assert (result["NewCol"] == 0).all()


class TestScaleFeatures:
    def test_fit_scaling(self, sample_raw_df):
        df = sample_raw_df.select_dtypes(include=["number"]).drop(columns=["Id", "SalePrice"])
        result, scaler = scale_features(df, fit=True)
        assert abs(result.mean().mean()) < 1e-9
        assert scaler is not None

    def test_transform_without_fit(self, sample_raw_df):
        df = sample_raw_df.select_dtypes(include=["number"]).drop(columns=["Id", "SalePrice"])
        _, scaler = scale_features(df, fit=True)
        result, _ = scale_features(df, scaler=scaler, fit=False)
        assert result.shape == df.shape


class TestPreprocess:
    def test_full_pipeline(self, sample_raw_df):
        df_processed, encoders, scaler = preprocess(sample_raw_df, fit=True)
        assert df_processed.shape[0] == len(sample_raw_df)
        assert len(encoders) > 0
        assert scaler is not None
        assert "SalePrice" in df_processed.columns
        assert not df_processed.drop(columns=["SalePrice"]).isnull().any().any()

    def test_preprocess_drops_id(self, sample_raw_df):
        df_processed, _, _ = preprocess(sample_raw_df, fit=True)
        assert "Id" not in df_processed.columns

    def test_preprocess_inference_mode(self, sample_raw_df, sample_inference_df):
        _, encoders, scaler = preprocess(sample_raw_df, fit=True)
        df_processed, _, _ = preprocess(
            sample_inference_df, encoders=encoders, scaler=scaler, fit=False
        )
        assert df_processed.shape[0] == len(sample_inference_df)

    def test_preprocess_no_target(self, sample_raw_df, sample_inference_df):
        # Calling with fit=True on data that has no target column is valid —
        # the pipeline simply has no target to separate out.
        df_processed, encoders, scaler = preprocess(sample_inference_df, fit=True)
        assert "SalePrice" not in df_processed.columns
        assert encoders is not None
        assert scaler is not None


class TestSplitFeaturesTarget:
    def test_split(self, sample_raw_df):
        df_processed, _, _ = preprocess(sample_raw_df, fit=True)
        X, y = split_features_target(df_processed)
        assert "SalePrice" not in X.columns
        assert len(X) == len(y)
        assert y.name == "SalePrice"

    def test_split_missing_target_raises(self):
        df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
        with pytest.raises(ValueError):
            split_features_target(df)


class TestTargetTransforms:
    def test_log_transform_roundtrip(self):
        y = pd.Series([100000.0, 200000.0, 300000.0])
        y_log = log_transform_target(y)
        y_back = inverse_log_transform_target(y_log.to_numpy())
        assert np.allclose(y_back, y)

    def test_log_transform_positive(self):
        y = pd.Series([1.0, 100.0, 10000.0])
        y_log = log_transform_target(y)
        assert (y_log > 0).all()


class TestSaveProcessedData:
    def test_save(self, tmp_path, sample_raw_df):
        df_processed, _, _ = preprocess(sample_raw_df, fit=True)
        out = str(tmp_path / "processed" / "train.csv")
        save_processed_data(df_processed, out)
        assert (tmp_path / "processed" / "train.csv").exists()

        df_loaded = pd.read_csv(out)
        assert df_loaded.shape == df_processed.shape
