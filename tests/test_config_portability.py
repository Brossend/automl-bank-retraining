"""Тесты переносимости конфигурации, скриптов и путей без привязки к локальной машине."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from orchestration.config import (
    ConfigurationError,
    load_airflow_config,
    resolve_ml_python,
)
from src.ab_config import load_router_settings

ROOT = Path(__file__).resolve().parents[1]


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_airflow_config_respects_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config").mkdir()
    raw = json.loads((ROOT / "config/airflow.json").read_bytes())
    (tmp_path / "config/airflow.json").write_text(json.dumps(raw))

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("DEMO_MLFLOW_TRACKING_URI", "http://demo-mlflow:5001")
    config = load_airflow_config(tmp_path)
    assert config.targets["workspace"].tracking_uri == "http://mlflow:5000"
    assert config.targets["demo"].tracking_uri == "http://demo-mlflow:5001"


def test_ab_router_settings_respect_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config").mkdir()
    raw = json.loads((ROOT / "config/ab_router.json").read_bytes())
    (tmp_path / "config/ab_router.json").write_text(json.dumps(raw))

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("AB_HOST", "0.0.0.0")
    monkeypatch.setenv("AB_PORT", "18000")
    monkeypatch.setenv("AB_DB_PATH", ".runtime/ab/smoke.sqlite3")

    settings = load_router_settings(tmp_path)
    assert settings.tracking_uri == "http://mlflow:5000"
    assert settings.host == "0.0.0.0"
    assert settings.port == 18000
    assert settings.db_path == (tmp_path / ".runtime/ab/smoke.sqlite3").resolve()


def test_resolve_ml_python_priority_and_clean_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.delenv("ML_PYTHON", raising=False)
    monkeypatch.delenv("MLFLOW_PYTHON", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))

    # If container /opt/venv/ml does not exist, an empty workspace fails cleanly.
    if not Path("/opt/venv/ml/bin/python").exists():
        with pytest.raises(ConfigurationError, match="Executable ML Python interpreter not found"):
            resolve_ml_python(ws)

    venv_py = _make_executable(ws / ".venv-ml/bin/python")
    assert resolve_ml_python(ws) == venv_py

    env_py = _make_executable(tmp_path / "custom/ml-python")
    monkeypatch.setenv("ML_PYTHON", str(env_py))
    assert resolve_ml_python(ws) == env_py


def test_no_hardcoded_developer_home_paths_in_project_code() -> None:
    forbidden = ("/home/" + "bross", "Users\\" + "bross", "Users/" + "bross")
    for folder in ("src", "orchestration", "scripts", "config", "dags", "tools", "tests"):
        for file_path in (ROOT / folder).rglob("*"):
            if not file_path.is_file() or "__pycache__" in file_path.parts:
                continue
            if file_path.suffix not in {".py", ".sh", ".json", ".yml", ".yaml"}:
                continue
            text = file_path.read_text(encoding="utf-8")
            for marker in forbidden:
                assert marker not in text, f"Found {marker!r} in {file_path}"
    assert os.access(ROOT / "scripts/_common.sh", os.R_OK)
