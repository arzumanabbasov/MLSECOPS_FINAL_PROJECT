"""Tests for src.model.experiments."""

from __future__ import annotations

import pandas as pd
import pytest

from src.model.experiments import (
    EXPERIMENT_CONFIGS,
    build_params,
    run_experiments,
    select_best,
)

TINY = {"n_estimators": 5, "max_depth": 2, "min_samples_leaf": 2}


class TestBuildParams:
    def test_overrides_are_applied_on_top_of_defaults(self):
        params = build_params({"max_depth": 9})
        assert params["max_depth"] == 9
        assert params["loss"] == "huber"
        assert params["random_state"] == 42

    def test_no_overrides_returns_defaults(self):
        assert build_params({})["n_estimators"] == 500


class TestExperimentConfigs:
    def test_configs_are_distinct(self):
        as_text = {name: sorted(cfg.items()) for name, cfg in EXPERIMENT_CONFIGS.items()}
        assert len({str(v) for v in as_text.values()}) == len(EXPERIMENT_CONFIGS)
        assert len(EXPERIMENT_CONFIGS) >= 5


class TestRunExperiments:
    def test_one_row_per_configuration(self, tmp_path, sample_raw_df):
        data_path = tmp_path / "train.csv"
        sample_raw_df.to_csv(str(data_path), index=False)

        results = run_experiments(
            str(data_path),
            configs={"a": TINY, "b": {**TINY, "max_depth": 3}},
            experiment_name="experiments-test",
        )

        assert list(results["name"]) == ["a", "b"]
        assert {"rmse", "mae", "r2", "rmsle", "cv_rmsle", "run_id"} <= set(results.columns)
        assert list(results["max_depth"]) == [2, 3]


class TestSelectBest:
    def test_picks_lowest_metric(self):
        results = pd.DataFrame({"name": ["a", "b", "c"], "cv_rmsle": [0.2, 0.1, 0.3]})
        assert select_best(results)["name"] == "b"

    def test_custom_metric(self):
        results = pd.DataFrame({"name": ["a", "b"], "rmse": [5.0, 3.0], "cv_rmsle": [0.1, 0.2]})
        assert select_best(results, metric="rmse")["name"] == "b"

    def test_empty_results_raise(self):
        with pytest.raises(ValueError, match="No experiment results"):
            select_best(pd.DataFrame())

    def test_unknown_metric_raises(self):
        with pytest.raises(ValueError, match="not found"):
            select_best(pd.DataFrame({"name": ["a"]}), metric="nope")
