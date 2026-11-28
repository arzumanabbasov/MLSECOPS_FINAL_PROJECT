"""Additional tests to cover app startup, model loading, and logger edge paths."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///test_mlruns.db")
os.environ.setdefault("LOGS_DIR", "test_logs")


class TestLifespanAndStartup:
    def test_lifespan_starts_and_loads_nothing(self, monkeypatch):
        """Lifespan runs, model load fails gracefully (no model trained)."""
        import src.api.app as app_module

        # Reset state
        app_module._model_state.update({
            "model": None, "encoders": None, "scaler": None,
            "feature_names": None, "model_version": None,
        })

        monkeypatch.setattr(
            app_module, "load_latest_model",
            MagicMock(side_effect=RuntimeError("no model")),
        )

        app_module._configure_mlflow()
        assert app_module.MLFLOW_TRACKING_URI is not None

        app_module._try_load_model()
        assert app_module._model_state["model"] is None

    def test_lifespan_loads_model_successfully(self, monkeypatch):
        """Lifespan loads a model and sets state."""
        import src.api.app as app_module

        scaler = StandardScaler().fit(np.zeros((5, 5)))
        monkeypatch.setattr(
            app_module, "load_latest_model",
            MagicMock(return_value=(MagicMock(), {}, scaler, ["a", "b"])),
        )
        monkeypatch.setattr(
            "src.api.app.mlflow.tracking.MlflowClient.get_latest_versions",
            MagicMock(return_value=[MagicMock(version="3")]),
        )

        app_module._try_load_model()
        assert app_module._model_state["model"] is not None
        assert app_module._model_state["feature_names"] == ["a", "b"]

    def test_lifespan_client_fails_sets_unknown_version(self, monkeypatch):
        """When registry lookup fails, version is set to unknown."""
        import src.api.app as app_module

        scaler = StandardScaler().fit(np.zeros((5, 5)))
        monkeypatch.setattr(
            app_module, "load_latest_model",
            MagicMock(return_value=(MagicMock(), {}, scaler, ["a"])),
        )
        monkeypatch.setattr(
            "src.api.app.mlflow.tracking.MlflowClient.get_latest_versions",
            MagicMock(side_effect=Exception("registry unreachable")),
        )

        app_module._try_load_model()
        assert app_module._model_state["model_version"] == "unknown"

    def test_full_app_with_lifespan(self, monkeypatch):
        """TestClient with lifespan enabled — model load fails, API still runs."""
        import src.api.app as app_module

        monkeypatch.setattr(
            app_module, "load_latest_model",
            MagicMock(side_effect=RuntimeError("no model")),
        )

        from src.api.app import app
        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            assert resp.json()["status"] == "ok"


class TestLoadLatestModel:
    def test_no_model_no_artifacts_raises(self, monkeypatch, tmp_path):
        """No registry and no local artifacts → RuntimeError."""
        from src.model import train as train_mod

        monkeypatch.setattr(
            train_mod, "ARTIFACTS_DIR", str(tmp_path / "nonexistent"),
        )
        # get_latest_versions raises → falls to artifacts check
        with patch(
            "mlflow.tracking.MlflowClient.get_latest_versions",
            side_effect=Exception("no registry"),
        ):
            with pytest.raises(RuntimeError, match="No trained model"):
                train_mod.load_latest_model()

    def test_load_from_local_artifacts(self, tmp_path, monkeypatch):
        """Load model artifacts from local fallback directory when registry unavailable."""
        import pickle
        from pathlib import Path
        from sklearn.linear_model import LinearRegression
        from src.model import train as train_mod

        artifacts = Path(tmp_path) / "artifacts"
        artifacts.mkdir()

        # Save dummy artifacts
        with open(artifacts / "encoders.pkl", "wb") as f:
            pickle.dump({}, f)
        with open(artifacts / "scaler.pkl", "wb") as f:
            pickle.dump(StandardScaler().fit(np.zeros((5, 5))), f)
        with open(artifacts / "feature_names.pkl", "wb") as f:
            pickle.dump(["f1", "f2"], f)

        monkeypatch.setattr(train_mod, "ARTIFACTS_DIR", str(artifacts))

        dummy_model = LinearRegression()

        with patch("mlflow.tracking.MlflowClient.get_latest_versions",
                   side_effect=Exception("no registry")), \
             patch("mlflow.sklearn.load_model", return_value=dummy_model):
            loaded_model, encoders, scaler, names = train_mod.load_latest_model()

        assert loaded_model is dummy_model
        assert encoders == {}
        assert names == ["f1", "f2"]


class TestLoggerEdgeCases:
    def test_log_request_with_list_payload(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        logger_mod.log_request("/train", [1, 2, 3])
        assert (tmp_path / "logs" / "requests.csv").exists()

    def test_log_prediction_logging_failure_handled(self, tmp_path, monkeypatch):
        """Even if the log directory is unusable, no exception escapes."""
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        # Make _ensure_csv fail by making parent a file
        (tmp_path / "logs").write_text("not a dir")

        # Should not raise
        logger_mod.log_prediction(
            run_id="r", instance_index=0,
            input_features={"a": 1}, predicted_price=1.0,
        )

    def test_log_request_logging_failure_handled(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        (tmp_path / "logs").write_text("not a dir")

        # Should not raise
        logger_mod.log_request("/x", {"a": 1})


class TestLoadFromRegistry:
    def test_preprocessing_artifacts_come_from_the_model_run(self, tmp_path, monkeypatch):
        """Encoders, scaler and feature names are fetched from the registered model's run."""
        import pickle

        from src.model import train as train_mod

        scaler = StandardScaler().fit(np.zeros((5, 5)))
        for name, obj in {
            "encoders.pkl": {"Alley": "enc"},
            "scaler.pkl": scaler,
            "feature_names.pkl": ["Alley", "LotArea"],
        }.items():
            with open(tmp_path / name, "wb") as f:
                pickle.dump(obj, f)

        fetched: list[tuple[str, str]] = []

        def fake_fetch(run_id: str, name: str):
            fetched.append((run_id, name))
            return tmp_path / name

        version = MagicMock(version="2", run_id="run-abc")
        dummy_model = MagicMock()
        monkeypatch.setattr(train_mod, "_fetch_run_artifact", fake_fetch)

        with patch("mlflow.tracking.MlflowClient.get_latest_versions", return_value=[version]), \
                patch("mlflow.sklearn.load_model", return_value=dummy_model):
            model, encoders, _, names = train_mod.load_latest_model()

        assert model is dummy_model
        assert encoders == {"Alley": "enc"}
        assert names == ["Alley", "LotArea"]
        assert {run for run, _ in fetched} == {"run-abc"}
        assert {name for _, name in fetched} == {"encoders.pkl", "scaler.pkl", "feature_names.pkl"}

    def test_fetch_run_artifact_downloads_from_run_uri(self, tmp_path):
        from src.model import train as train_mod

        target = tmp_path / "encoders.pkl"
        with patch("src.model.train.mlflow_artifacts.download_artifacts", return_value=str(target)) as download:
            result = train_mod._fetch_run_artifact("run-xyz", "encoders.pkl")

        download.assert_called_once_with(artifact_uri="runs:/run-xyz/encoders.pkl")
        assert result == target


class TestTestsDoNotTouchRealArtifacts:
    def test_artifacts_dir_is_isolated(self):
        from src.model import train as train_mod

        assert train_mod.ARTIFACTS_DIR != "artifacts"
