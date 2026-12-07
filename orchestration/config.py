"""Чтение и валидация конфигурации Airflow-оркестрации без ML-зависимостей."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class ConfigurationError(ValueError):
    """Некорректная конфигурация или параметры запуска оркестрации."""


@dataclass(frozen=True)
class TargetEnvironment:
    name: str
    project_root: Path
    tracking_uri: str
    airflow_runs_dir: Path


@dataclass(frozen=True)
class AirflowConfig:
    dag_id: str
    schedule: str
    timezone: str
    start_date: str
    catchup: bool
    max_active_runs: int
    retries: int
    retry_delay_seconds: int
    execution_timeout_seconds: int
    dagrun_timeout_seconds: int
    default_scenario: str
    allowed_scenarios: tuple[str, ...]
    default_target: str
    expected_versions: dict[str, str]
    data_fingerprint: str
    targets: dict[str, TargetEnvironment]


def _resolve_under_workspace(workspace: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    resolved = (
        (workspace / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    )
    if not resolved.is_relative_to(workspace.resolve()):
        raise ConfigurationError(f"Configured path escapes workspace: {raw_path}")
    return resolved


def _validate_http_uri(uri: str) -> str:
    parsed = urlparse(uri)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(f"Invalid MLflow tracking URI: {uri}")
    return uri.rstrip("/")


def load_airflow_config(workspace_root: Path) -> AirflowConfig:
    workspace = workspace_root.resolve()
    config_path = workspace / "config/airflow.json"
    try:
        raw = json.loads(config_path.read_bytes())
        if not isinstance(raw, dict):
            raise TypeError("config/airflow.json must be a JSON object")
        dag_id = str(raw["dag_id"])
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", dag_id):
            raise ConfigurationError(f"Invalid dag_id: {dag_id}")
        allowed = tuple(str(item) for item in raw["allowed_scenarios"])
        if not allowed or any(not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", item) for item in allowed):
            raise ConfigurationError("Invalid allowed_scenarios in config/airflow.json")
        default_scenario = str(raw["default_scenario"])
        if default_scenario not in allowed:
            raise ConfigurationError("default_scenario must belong to allowed_scenarios")
        targets_raw: dict[str, Any] = raw["targets"]
        targets: dict[str, TargetEnvironment] = {}
        for name, item in targets_raw.items():
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", str(name)):
                raise ConfigurationError(f"Invalid target name: {name}")
            target_name = str(name)
            tracking_raw = str(item["tracking_uri"])
            runs_raw = str(item["airflow_runs_dir"])
            if target_name == "workspace":
                tracking_raw = os.environ.get("MLFLOW_TRACKING_URI") or tracking_raw
                runs_raw = os.environ.get("AIRFLOW_RUNS_DIR") or runs_raw
            elif target_name == "demo":
                tracking_raw = os.environ.get("DEMO_MLFLOW_TRACKING_URI") or tracking_raw
            targets[target_name] = TargetEnvironment(
                name=target_name,
                project_root=_resolve_under_workspace(workspace, str(item["project_root"])),
                tracking_uri=_validate_http_uri(tracking_raw),
                airflow_runs_dir=_resolve_under_workspace(workspace, runs_raw),
            )
        if "workspace" not in targets or "demo" not in targets:
            raise ConfigurationError("Both 'workspace' and 'demo' targets must be configured")
        ws_target, demo_target = targets["workspace"], targets["demo"]
        if (
            ws_target.project_root == demo_target.project_root
            or ws_target.tracking_uri == demo_target.tracking_uri
            or ws_target.airflow_runs_dir == demo_target.airflow_runs_dir
        ):
            raise ConfigurationError("Workspace and demo targets must remain strictly isolated")
        default_target = str(raw["default_target"])
        if default_target not in targets:
            raise ConfigurationError("default_target must be present in targets")
        data_fp = str(raw["data_fingerprint"])
        if not re.fullmatch(r"[0-9a-f]{64}", data_fp):
            raise ConfigurationError("Invalid data_fingerprint in config/airflow.json")
        expected_versions = {str(k): str(v) for k, v in dict(raw["expected_versions"]).items()}
        return AirflowConfig(
            dag_id=dag_id,
            schedule=str(raw["schedule"]),
            timezone=str(raw["timezone"]),
            start_date=str(raw["start_date"]),
            catchup=bool(raw["catchup"]),
            max_active_runs=int(raw["max_active_runs"]),
            retries=int(raw["retries"]),
            retry_delay_seconds=int(raw["retry_delay_seconds"]),
            execution_timeout_seconds=int(raw["execution_timeout_seconds"]),
            dagrun_timeout_seconds=int(raw["dagrun_timeout_seconds"]),
            default_scenario=default_scenario,
            allowed_scenarios=allowed,
            default_target=default_target,
            expected_versions=expected_versions,
            data_fingerprint=data_fp,
            targets=targets,
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        if isinstance(exc, ConfigurationError):
            raise
        raise ConfigurationError(f"Invalid Airflow configuration: {exc}") from exc


def resolve_ml_python(workspace_root: Path) -> Path:
    candidates: list[Path] = []
    for env_var in ("ML_PYTHON", "MLFLOW_PYTHON"):
        configured = os.environ.get(env_var)
        if configured:
            candidates.append(Path(configured))
    candidates.extend(
        [
            workspace_root / ".venv-ml/bin/python",
            workspace_root / ".venv/bin/python",
            Path("/opt/venv/ml/bin/python"),
            Path.home() / ".automl-bank-stage1/ml/bin/python",
        ]
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise ConfigurationError(
        "Executable ML Python interpreter not found (checked ML_PYTHON, MLFLOW_PYTHON, "
        ".venv-ml, .venv, /opt/venv/ml, ~/.automl-bank-stage1/ml)"
    )
