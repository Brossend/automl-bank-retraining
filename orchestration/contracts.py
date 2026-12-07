"""Контракты идентификаторов, XCom, безопасного запуска CLI и отчётов DAG Run."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from orchestration.config import AirflowConfig, ConfigurationError, TargetEnvironment

CLI_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

BUSINESS_STATUSES = (
    "no_drift",
    "awaiting_ab",
    "candidate_retained",
    "candidate_rejected",
    "candidate_registered",
    "failed",
)


@dataclass(frozen=True)
class RunIdentifiers:
    dag_id: str
    airflow_run_id: str
    pipeline_run_id: str
    check_id: str
    retraining_id: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def validate_cli_identifier(value: str, label: str) -> str:
    if not CLI_ID_PATTERN.fullmatch(value):
        raise ConfigurationError(f"Invalid {label}: {value!r}")
    return value


def validate_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ConfigurationError(f"Invalid SHA-256 for {label}: {value!r}")
    return value


def derive_run_identifiers(dag_id: str, airflow_run_id: str) -> RunIdentifiers:
    if not dag_id.strip() or not airflow_run_id.strip():
        raise ConfigurationError("dag_id and airflow_run_id must be non-empty")
    digest = hashlib.sha256(f"{dag_id}\0{airflow_run_id}".encode()).hexdigest()[:16]
    return RunIdentifiers(
        dag_id=dag_id,
        airflow_run_id=airflow_run_id,
        pipeline_run_id=validate_cli_identifier(f"run-{digest}", "pipeline_run_id"),
        check_id=validate_cli_identifier(f"chk-{digest}", "check_id"),
        retraining_id=validate_cli_identifier(f"ret-{digest}", "retraining_id"),
    )


def validate_scenario(config: AirflowConfig, scenario: object) -> str:
    if not isinstance(scenario, str) or scenario not in config.allowed_scenarios:
        raise ConfigurationError(
            f"Unsupported scenario {scenario!r}; expected one of {config.allowed_scenarios}"
        )
    return scenario


def validate_target(config: AirflowConfig, target: object) -> TargetEnvironment:
    if not isinstance(target, str) or target not in config.targets:
        raise ConfigurationError(
            f"Unsupported target {target!r}; expected one of {tuple(config.targets)}"
        )
    return config.targets[target]


def build_python_cli_args(
    python_executable: Path,
    module_name: str,
    arguments: Sequence[str],
) -> list[str]:
    if not python_executable.is_absolute():
        raise ConfigurationError("Python executable path must be absolute")
    if not re.fullmatch(r"[a-z][a-z0-9_.]*", module_name):
        raise ConfigurationError(f"Invalid Python module name: {module_name!r}")
    sanitized = [str(arg) for arg in arguments]
    if any("\0" in item or "\n" in item or "\r" in item for item in sanitized):
        raise ConfigurationError("CLI argument contains forbidden control characters")
    return [str(python_executable), "-m", module_name, *sanitized]


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    )
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def read_json_object(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return dict(data)


def validate_xcom_metadata(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Verify XCom payload stays compact and excludes dataframes, models, or bulk arrays."""
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > 32768:
        raise ConfigurationError("XCom metadata exceeds 32 KiB compact contract")
    return dict(payload)


def build_final_report(
    *,
    identifiers: RunIdentifiers,
    scenario: str,
    target: str,
    started_at: str | None,
    finished_at: str | None,
    task_states: Mapping[str, str],
    preflight: Mapping[str, Any] | None,
    monitoring: Mapping[str, Any] | None,
    training: Mapping[str, Any] | None,
    validation: Mapping[str, Any] | None,
    registration: Mapping[str, Any] | None,
    business_status: str,
    reason: str | None = None,
) -> dict[str, Any]:
    if business_status not in BUSINESS_STATUSES:
        raise ConfigurationError(f"Invalid business_status: {business_status!r}")
    reg_after = (registration or {}).get("after") or {}
    pre_registry = (preflight or {}).get("registry_before") or {}
    production_before = pre_registry.get("production")
    staging_before = pre_registry.get("staging")
    production_after = reg_after.get("production", production_before)
    staging_after = reg_after.get("staging", staging_before)
    mlflow_run_id = (
        (registration or {}).get("candidate_run_id")
        or (validation or {}).get("candidate_run_id")
        or (training or {}).get("serving_run_id")
    )
    return {
        "dag_id": identifiers.dag_id,
        "airflow_run_id": identifiers.airflow_run_id,
        "pipeline_run_id": identifiers.pipeline_run_id,
        "check_id": identifiers.check_id,
        "retraining_id": identifiers.retraining_id,
        "scenario": scenario,
        "target": target,
        "started_at": started_at,
        "finished_at": finished_at or datetime.now(UTC).isoformat(),
        "task_states": dict(task_states),
        "psi": (
            {
                "status": monitoring.get("status"),
                "max_psi": monitoring.get("max_psi"),
                "drifted_features": monitoring.get("drifted_features"),
                "retraining_required": monitoring.get("retraining_required"),
                "current_window_fingerprint": monitoring.get("current_window_fingerprint"),
            }
            if monitoring
            else None
        ),
        "retraining_decision": (
            {
                "retraining_required": monitoring.get("retraining_required"),
                "branch": business_status,
            }
            if monitoring
            else None
        ),
        "automl_result": (
            {
                "status": training.get("status"),
                "attempt_id": training.get("attempt_id"),
                "reused": training.get("reused"),
                "eligible_for_staging": training.get("eligible_for_staging"),
                "serving_run_id": training.get("serving_run_id"),
                "model_uri": training.get("model_uri"),
            }
            if training
            else None
        ),
        "admission_decision": (
            {
                "status": validation.get("status"),
                "eligible_for_staging": validation.get("eligible_for_staging"),
                "baseline_version": validation.get("baseline_version"),
                "validation": validation.get("validation"),
                "reason": validation.get("reason"),
            }
            if validation
            else None
        ),
        "registration_result": (
            {
                "operation_id": registration.get("operation_id"),
                "status": registration.get("status"),
                "candidate_version": registration.get("candidate_version"),
                "challenger_alias": registration.get("challenger_alias"),
                "model_sha256": registration.get("model_sha256"),
                "reason": registration.get("reason"),
            }
            if registration
            else None
        ),
        "production_before": production_before,
        "production_after": production_after,
        "staging_before": staging_before,
        "staging_after": staging_after,
        "mlflow_run_id": mlflow_run_id,
        "reason": reason,
        "business_status": business_status,
    }
