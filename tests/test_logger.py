"""Tests for src.api.logger."""

from __future__ import annotations

import os

os.environ["LOGS_DIR"] = "test_logs"


class TestLogRequest:
    def test_log_creates_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        logger_mod.log_request("/test", {"key": "value"})

        log_file = tmp_path / "logs" / "requests.csv"
        assert log_file.exists()

    def test_log_request_content(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        logger_mod.log_request("/predict", {"instances": [{"a": 1}]})

        import csv
        with open(str(tmp_path / "logs" / "requests.csv"), "r") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 1
        assert rows[0]["endpoint"] == "/predict"

    def test_log_request_does_not_raise_on_bad_data(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        # Pass a non-serialisable object — should handle gracefully
        class NotSerializable:
            pass

        logger_mod.log_request("/test", NotSerializable())


class TestLogPrediction:
    def test_log_prediction_creates_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        logger_mod.log_prediction(
            run_id="run123",
            instance_index=0,
            input_features={"GrLivArea": 1500},
            predicted_price=200000.0,
        )

        log_file = tmp_path / "logs" / "predictions.csv"
        assert log_file.exists()

    def test_log_prediction_content(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        logger_mod.log_prediction(
            run_id="run_abc",
            instance_index=2,
            input_features={"feat": 42},
            predicted_price=350000.0,
        )

        import csv
        with open(str(tmp_path / "logs" / "predictions.csv"), "r") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 1
        assert rows[0]["run_id"] == "run_abc"
        assert rows[0]["predicted_price"] == "350000.0"


class TestLoadPredictionLog:
    def test_returns_empty_when_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        result = logger_mod.load_prediction_log()
        assert result == []

    def test_returns_rows_after_logging(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
        import importlib
        import src.api.logger as logger_mod
        importlib.reload(logger_mod)

        logger_mod.log_prediction(
            run_id="x",
            instance_index=0,
            input_features={"a": 1},
            predicted_price=100.0,
        )
        rows = logger_mod.load_prediction_log()
        assert len(rows) == 1
        assert rows[0]["run_id"] == "x"
