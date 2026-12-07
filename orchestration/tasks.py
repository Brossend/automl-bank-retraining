"""Адаптеры задач оркестрации для вызова ML-модулей из Airflow без ML-импортов."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

from orchestration.config import (
    AirflowConfig,
    TargetEnvironment,
    load_airflow_config,
    resolve_ml_python,
)
from orchestration.contracts import (
    RunIdentifiers,
    atomic_write_json,
    build_final_report,
    build_python_cli_args,
    derive_run_identifiers,
    read_json_object,
    validate_cli_identifier,
    validate_scenario,
    validate_sha256,
    validate_target,
    validate_xcom_metadata,
)

LOGGER = logging.getLogger(__name__)


class FatalOrchestrationError(RuntimeError):
    """Детерминированная ошибка конфигурации, данных или целостности без retry."""


class TransientOrchestrationError(RuntimeError):
    """Инфраструктурная или процессная ошибка, допускающая один повтор."""


_TRANSIENT_FAILURE_MARKERS = (
    "connectionerror",
    "connection refused",
    "connection aborted",
    "connectionreseterror",
    "remotedisconnected",
    "timed out",
    "timeout",
    "temporarily unavailable",
    "service unavailable",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "max retries exceeded",
    "database is locked",
    "sqlite3.operationalerror",
)

_FATAL_FAILURE_MARKERS = (
    "schemaerror",
    "configurationerror",
    "integrityerror",
    "data_fingerprint",
    "fingerprint mismatch",
    "sha256",
    "checksum",
    "corrupted",
    "missing required",
    "filenotfounderror",
    "expected_check_id",
    "baseline_version",
    "validation_error",
    "valueerror:",
    "keyerror:",
    "already exists",
    "resource_already_exists",
    "not eligible",
    "unsupported",
)


def classify_subprocess_failure(
    process_name: str,
    returncode: int,
    stderr: str,
    stdout: str,
    *,
    default_transient: bool = True,
) -> FatalOrchestrationError | TransientOrchestrationError:
    """Разделение детерминированных ошибок конфигурации/целостности и временных сбоев."""
    detail = stderr.strip() or stdout.strip() or f"exit {returncode}"
    message = f"{process_name} failed (exit {returncode}): {detail}"
    lowered = f"{stderr}\n{stdout}".lower()
    if any(marker in lowered for marker in _FATAL_FAILURE_MARKERS) or returncode == 2:
        return FatalOrchestrationError(message)
    if any(marker in lowered for marker in _TRANSIENT_FAILURE_MARKERS):
        return TransientOrchestrationError(message)
    if default_transient:
        return TransientOrchestrationError(message)
    return FatalOrchestrationError(message)


def _parse_last_json_line(stdout: str, context: str) -> dict[str, Any]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("{") and line.endswith("}"):
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                return dict(parsed)
    raise TransientOrchestrationError(f"{context} did not output a JSON object")


def _run_ml_subprocess(
    ml_python: Path,
    project_root: Path,
    tracking_uri: str,
    module_name: str,
    arguments: list[str],
    *,
    inline_code: str | None = None,
) -> subprocess.CompletedProcess[str]:
    if inline_code is not None:
        cmd = [str(ml_python), "-c", inline_code]
    else:
        cmd = build_python_cli_args(ml_python, module_name, arguments)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
        "MLFLOW_TRACKING_URI": tracking_uri,
        "MLFLOW_REGISTRY_URI": tracking_uri,
        "PYTHONPATH": str(project_root),
    }
    return subprocess.run(
        cmd,
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )


def _check_mlflow_health(tracking_uri: str) -> None:
    try:
        with urlopen(f"{tracking_uri}/health", timeout=5) as response:
            if response.status != 200:
                raise TransientOrchestrationError(f"MLflow health returned HTTP {response.status}")
    except (URLError, TimeoutError, OSError) as exc:
        raise TransientOrchestrationError(f"MLflow unavailable at {tracking_uri}: {exc}") from exc


def _check_ml_versions(
    ml_python: Path, target: TargetEnvironment, config: AirflowConfig
) -> dict[str, str]:
    probe = (
        "import json, platform, mlflow, pycaret; "
        "print(json.dumps({'python': platform.python_version(), "
        "'mlflow': mlflow.__version__, 'pycaret': pycaret.__version__}))"
    )
    proc = _run_ml_subprocess(
        ml_python,
        target.project_root,
        target.tracking_uri,
        "platform",
        [],
        inline_code=probe,
    )
    if proc.returncode != 0:
        raise FatalOrchestrationError(f"ML environment import probe failed: {proc.stderr.strip()}")
    versions = _parse_last_json_line(proc.stdout, "ML version probe")
    for lib, expected in config.expected_versions.items():
        if versions.get(lib) != expected:
            raise FatalOrchestrationError(
                f"Unexpected {lib} version {versions.get(lib)!r}, expected {expected!r}"
            )
    return {str(k): str(v) for k, v in versions.items()}


def _check_required_files(target: TargetEnvironment, scenario: str, expected_fp: str) -> None:
    root = target.project_root
    required = (
        root / "config/drift.json",
        root / "config/automl.json",
        root / "config/registry.json",
        root / "data/processed/bank-marketing/split_manifest.json",
        root / "data/processed/bank-marketing/schema.json",
        root / "data/processed/bank-marketing/historical_train.csv",
        root / "data/processed/bank-marketing/reference.csv",
        root / "data/processed/bank-marketing/new_data_pool.csv",
        root / "data/processed/bank-marketing/validation.csv",
        root / "data/drift/reference_profile.json",
        root / f"data/drift/{scenario}/current_features.csv",
    )
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        raise FatalOrchestrationError(f"Missing required project files: {missing}")
    drift_cfg = read_json_object(root / "config/drift.json")
    if drift_cfg.get("dataset_fingerprint") != expected_fp:
        raise FatalOrchestrationError("config/drift.json dataset_fingerprint mismatch")
    lifecycle_dir = root / "reports/registry/lifecycle"
    if lifecycle_dir.is_dir():
        for journal_path in sorted(lifecycle_dir.glob("*.json")):
            if read_json_object(journal_path).get("status") != "completed":
                raise FatalOrchestrationError(
                    f"Unfinished Registry lifecycle operation: {journal_path.stem}"
                )


def _inspect_registry_state(
    ml_python: Path,
    target: TargetEnvironment,
    retraining_id: str,
    expected_fp: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    root = target.project_root
    uri = target.tracking_uri
    list_proc = _run_ml_subprocess(
        ml_python,
        root,
        uri,
        "src.manage_registry",
        ["--project-root", str(root), "--tracking-uri", uri, "list"],
    )
    if list_proc.returncode != 0:
        raise classify_subprocess_failure(
            "manage_registry list",
            list_proc.returncode,
            list_proc.stderr,
            list_proc.stdout,
            default_transient=True,
        )
    listed = _parse_last_json_line(list_proc.stdout, "manage_registry list")
    versions: list[dict[str, Any]] = list(listed.get("versions") or [])
    aliases: dict[str, str] = {str(k): str(v) for k, v in (listed.get("aliases") or {}).items()}
    production_versions = [item for item in versions if item.get("stage") == "Production"]
    if not production_versions:
        raise FatalOrchestrationError(
            "Production model is missing in MLflow Registry. "
            "Initialize baseline first via: python -m src.train_baseline"
        )
    if len(production_versions) != 1:
        raise FatalOrchestrationError("Registry must have exactly one Production version")
    prod = production_versions[0]
    if prod.get("status") != "READY" or aliases.get("champion") != str(prod.get("version")):
        raise FatalOrchestrationError("Production version must be READY and match champion alias")
    if prod.get("tags", {}).get("data_fingerprint") != expected_fp:
        raise FatalOrchestrationError("Production model data_fingerprint mismatch")

    verify_prod = _run_ml_subprocess(
        ml_python,
        root,
        uri,
        "src.manage_registry",
        [
            "--project-root",
            str(root),
            "--tracking-uri",
            uri,
            "verify",
            "--version",
            str(prod["version"]),
        ],
    )
    if verify_prod.returncode != 0:
        raise classify_subprocess_failure(
            "Production verification",
            verify_prod.returncode,
            verify_prod.stderr,
            verify_prod.stdout,
            default_transient=False,
        )
    prod_verified = _parse_last_json_line(verify_prod.stdout, "manage_registry verify production")[
        "verified"
    ]

    staging_versions = [item for item in versions if item.get("stage") == "Staging"]
    challenger = aliases.get("challenger")
    existing_staging: dict[str, Any] | None = None
    if len(staging_versions) > 1:
        raise FatalOrchestrationError(
            "Registry has multiple Staging versions; manual review needed"
        )
    if len(staging_versions) == 1:
        stg = staging_versions[0]
        if stg.get("status") != "READY":
            raise FatalOrchestrationError("Existing Staging version is not READY")
        stg_retraining_id = stg.get("tags", {}).get("retraining_id")
        if challenger == str(stg["version"]):
            pass
        elif challenger is None and stg_retraining_id == retraining_id:
            LOGGER.info(
                "Detected interrupted Staging registration for current cycle %s", retraining_id
            )
        else:
            raise FatalOrchestrationError("Registry Staging and challenger alias are inconsistent")
        verify_stg = _run_ml_subprocess(
            ml_python,
            root,
            uri,
            "src.manage_registry",
            [
                "--project-root",
                str(root),
                "--tracking-uri",
                uri,
                "verify",
                "--version",
                str(stg["version"]),
            ],
        )
        if verify_stg.returncode != 0:
            raise classify_subprocess_failure(
                "Staging verification",
                verify_stg.returncode,
                verify_stg.stderr,
                verify_stg.stdout,
                default_transient=False,
            )
        existing_staging = _parse_last_json_line(
            verify_stg.stdout, "manage_registry verify staging"
        )["verified"]
    elif challenger is not None:
        raise FatalOrchestrationError("challenger alias points to a version not in Staging")

    snapshot = {
        "model_name": listed.get("model_name"),
        "aliases": aliases,
        "production": {
            "version": str(prod_verified["version"]),
            "stage": prod_verified["stage"],
            "status": prod_verified["status"],
            "run_id": prod_verified["run_id"],
            "model_sha256": prod_verified["model_sha256"],
        },
        "staging": (
            [
                {
                    "version": str(existing_staging["version"]),
                    "stage": existing_staging["stage"],
                    "status": existing_staging["status"],
                    "run_id": existing_staging["run_id"],
                    "model_sha256": existing_staging["model_sha256"],
                    "retraining_id": existing_staging.get("tags", {}).get("retraining_id"),
                }
            ]
            if existing_staging
            else []
        ),
    }
    return snapshot, existing_staging


def _inspect_completed_ab_evaluation(
    project_root: Path,
    prod_verified: Mapping[str, Any],
    existing_staging: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if existing_staging is None:
        return None
    eval_root = project_root / "reports/ab/evaluation"
    if not eval_root.is_dir():
        return None
    prod_ver = str(prod_verified["version"])
    cand_ver = str(existing_staging["version"])
    prod_sha = str(prod_verified["model_sha256"])
    cand_sha = str(existing_staging["model_sha256"])
    for exp_dir in sorted(eval_root.iterdir()):
        if not exp_dir.is_dir():
            continue
        decision_file = exp_dir / "release_decision.json"
        if not decision_file.is_file():
            continue
        try:
            decision = read_json_object(decision_file)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        verdict = str(decision.get("verdict") or "")
        if (
            str(decision.get("production_version") or "") == prod_ver
            and str(decision.get("candidate_version") or "") == cand_ver
            and str(decision.get("production_sha256") or "") == prod_sha
            and str(decision.get("candidate_sha256") or "") == cand_sha
            and verdict in {"inconclusive", "retain_production"}
            and decision.get("promote_allowed") is False
        ):
            return {
                "experiment_id": str(decision.get("experiment_id") or exp_dir.name),
                "verdict": verdict,
                "decision_status": str(decision.get("decision_status") or verdict),
                "promote_allowed": False,
                "next_step": "awaiting_operator_decision",
            }
    return None


def preflight_checks(
    *,
    workspace_root: Path,
    dag_id: str,
    airflow_run_id: str,
    scenario: object,
    target_name: object,
) -> dict[str, Any]:
    config = load_airflow_config(workspace_root)
    valid_scenario = validate_scenario(config, scenario)
    target = validate_target(config, target_name)
    identifiers = derive_run_identifiers(dag_id, airflow_run_id)
    ml_python = resolve_ml_python(workspace_root)
    versions = _check_ml_versions(ml_python, target, config)
    _check_mlflow_health(target.tracking_uri)
    _check_required_files(target, valid_scenario, config.data_fingerprint)
    registry_before, existing_staging = _inspect_registry_state(
        ml_python, target, identifiers.retraining_id, config.data_fingerprint
    )
    completed_ab = _inspect_completed_ab_evaluation(
        target.project_root, registry_before["production"], existing_staging
    )
    run_dir = target.airflow_runs_dir / identifiers.pipeline_run_id
    payload = {
        "started_at": datetime.now(UTC).isoformat(),
        **identifiers.as_dict(),
        "scenario": valid_scenario,
        "target": target.name,
        "project_root": str(target.project_root),
        "tracking_uri": target.tracking_uri,
        "run_dir": str(run_dir),
        "ml_python": str(ml_python),
        "versions": versions,
        "data_fingerprint": config.data_fingerprint,
        "registry_before": registry_before,
        "completed_ab_evaluation": completed_ab,
        "existing_staging": (
            {
                "version": str(existing_staging["version"]),
                "run_id": existing_staging["run_id"],
                "model_sha256": existing_staging["model_sha256"],
                "retraining_id": existing_staging.get("tags", {}).get("retraining_id"),
            }
            if existing_staging
            else None
        ),
    }
    atomic_write_json(run_dir / "preflight.json", payload)
    return validate_xcom_metadata(payload)


def run_drift_monitoring(
    *,
    workspace_root: Path,
    preflight: Mapping[str, Any],
) -> dict[str, Any]:
    config = load_airflow_config(workspace_root)
    scenario = validate_scenario(config, preflight["scenario"])
    target = validate_target(config, preflight["target"])
    check_id = validate_cli_identifier(str(preflight["check_id"]), "check_id")
    run_dir = Path(str(preflight["run_dir"]))
    decision_path = run_dir / "decision.json"
    ml_python = resolve_ml_python(workspace_root)
    proc = _run_ml_subprocess(
        ml_python,
        target.project_root,
        target.tracking_uri,
        "src.monitor_drift",
        [
            "--root",
            str(target.project_root),
            "--check-id",
            check_id,
            "--tracking-uri",
            target.tracking_uri,
            "check",
            scenario,
            "--decision-out",
            str(decision_path),
        ],
    )
    if proc.returncode != 0:
        raise classify_subprocess_failure(
            "monitor_drift", proc.returncode, proc.stderr, proc.stdout, default_transient=True
        )
    if not decision_path.is_file():
        raise TransientOrchestrationError("monitor_drift finished without creating decision.json")
    decision = read_json_object(decision_path)
    status = decision.get("status")
    retraining_required = decision.get("retraining_required")
    if (
        decision.get("check_id") != check_id
        or decision.get("scenario") != scenario
        or status not in ("ok_no_drift", "ok_drift")
        or decision.get("dataset_fingerprint") != config.data_fingerprint
        or not isinstance(retraining_required, bool)
        or (status == "ok_drift") != retraining_required
    ):
        raise FatalOrchestrationError(f"Invalid monitoring decision payload: {decision}")
    current_fp = validate_sha256(
        decision.get("current_window_fingerprint"), "current_window_fingerprint"
    )
    return validate_xcom_metadata(
        {
            "decision_path": str(decision_path),
            "check_id": check_id,
            "scenario": scenario,
            "status": status,
            "max_psi": float(decision["max_psi"]),
            "drifted_features": list(decision.get("drifted_features") or []),
            "retraining_required": retraining_required,
            "current_window_fingerprint": current_fp,
            "dataset_fingerprint": decision["dataset_fingerprint"],
        }
    )


def choose_drift_branch(
    *,
    preflight: Mapping[str, Any],
    monitoring: Mapping[str, Any],
) -> str:
    if not monitoring.get("retraining_required"):
        return "record_no_drift"
    existing_staging = preflight.get("existing_staging")
    if isinstance(existing_staging, Mapping):
        if existing_staging.get("retraining_id") == preflight.get("retraining_id"):
            return "train_candidate"
        completed_ab = preflight.get("completed_ab_evaluation")
        if isinstance(completed_ab, Mapping) and completed_ab.get("verdict") in {
            "inconclusive",
            "retain_production",
        }:
            return "record_candidate_retained"
        return "record_awaiting_ab"
    return "train_candidate"


def run_candidate_training(
    *,
    workspace_root: Path,
    preflight: Mapping[str, Any],
    monitoring: Mapping[str, Any],
) -> dict[str, Any]:
    config = load_airflow_config(workspace_root)
    scenario = validate_scenario(config, preflight["scenario"])
    if scenario != "contact_drift":
        raise FatalOrchestrationError(
            f"Retraining is only allowed for contact_drift, got {scenario}"
        )
    target = validate_target(config, preflight["target"])
    check_id = validate_cli_identifier(str(preflight["check_id"]), "check_id")
    retraining_id = validate_cli_identifier(str(preflight["retraining_id"]), "retraining_id")
    decision_path = Path(str(monitoring["decision_path"]))
    run_dir = Path(str(preflight["run_dir"]))
    ml_python = resolve_ml_python(workspace_root)

    proc = _run_ml_subprocess(
        ml_python,
        target.project_root,
        target.tracking_uri,
        "src.train_candidate",
        [
            "--project-root",
            str(target.project_root),
            "--scenario",
            scenario,
            "--expected-check-id",
            check_id,
            "--retraining-id",
            retraining_id,
            "--tracking-uri",
            target.tracking_uri,
            "--decision-file",
            str(decision_path),
        ],
    )
    if proc.returncode != 0:
        raise classify_subprocess_failure(
            "train_candidate", proc.returncode, proc.stderr, proc.stdout, default_transient=True
        )
    cycle_dir = target.project_root / "reports/retraining" / retraining_id
    exec_result = read_json_object(cycle_dir / "execution_result.json")
    completed = read_json_object(cycle_dir / "completed.json")
    if (
        exec_result.get("status") != "completed"
        or completed.get("status") != "completed"
        or exec_result.get("retraining_id") != retraining_id
        or exec_result.get("check_id") != check_id
        or {**exec_result, "reused": False} != {**completed, "reused": False}
    ):
        raise FatalOrchestrationError(
            "Retraining execution_result.json and completed.json disagree"
        )

    attempt_dir = target.project_root / str(exec_result["reports"])
    manifest = read_json_object(attempt_dir / "training_manifest.json")
    if manifest.get("current_window_fingerprint") != monitoring.get("current_window_fingerprint"):
        raise FatalOrchestrationError(
            "Current window fingerprint changed between monitoring and training"
        )
    prod_snap = read_json_object(attempt_dir / "production_snapshot.json")
    expected_prod = preflight["registry_before"]["production"]
    if (
        prod_snap.get("version") != expected_prod["version"]
        or prod_snap.get("model_sha256") != expected_prod["model_sha256"]
    ):
        raise FatalOrchestrationError("Production model changed before/during candidate training")

    serving = dict(exec_result["serving"])
    summary = {
        "status": "completed",
        "retraining_id": retraining_id,
        "check_id": check_id,
        "attempt_id": str(exec_result["attempt_id"]),
        "reused": bool(exec_result.get("reused", False)),
        "eligible_for_staging": bool(exec_result["eligible_for_staging"]),
        "serving_run_id": str(serving["serving_run_id"]),
        "model_uri": str(serving["model_uri"]),
        "mlflow_model_sha256": str(serving["mlflow_model_sha256"]),
        "reports_dir": str(attempt_dir),
    }
    atomic_write_json(run_dir / "training_result.json", summary)
    return validate_xcom_metadata(summary)


def validate_candidate_branch(
    *,
    workspace_root: Path,
    preflight: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    config = load_airflow_config(workspace_root)
    target = validate_target(config, preflight["target"])
    retraining_id = validate_cli_identifier(str(preflight["retraining_id"]), "retraining_id")
    run_dir = Path(str(preflight["run_dir"]))
    ml_python = resolve_ml_python(workspace_root)

    proc = _run_ml_subprocess(
        ml_python,
        target.project_root,
        target.tracking_uri,
        "src.manage_registry",
        [
            "--project-root",
            str(target.project_root),
            "--tracking-uri",
            target.tracking_uri,
            "review-candidate",
            "--retraining-id",
            retraining_id,
        ],
    )
    if proc.returncode != 0:
        raise classify_subprocess_failure(
            "Candidate review", proc.returncode, proc.stderr, proc.stdout, default_transient=False
        )
    review = _parse_last_json_line(proc.stdout, "manage_registry review-candidate")
    atomic_write_json(run_dir / "validation_review.json", review)
    status = review.get("status")
    if status == "rejected":
        return "record_candidate_rejected", validate_xcom_metadata(review)
    if status != "completed" or review.get("eligible_for_staging") is not True:
        raise FatalOrchestrationError(review.get("reason") or "Unexpected review-candidate output")
    expected_prod = preflight["registry_before"]["production"]
    if review.get("baseline_version") != expected_prod["version"]:
        raise FatalOrchestrationError("Reviewed candidate baseline version is stale")
    return "register_candidate", validate_xcom_metadata(review)


def run_candidate_registration(
    *,
    workspace_root: Path,
    preflight: Mapping[str, Any],
    training: Mapping[str, Any],
) -> dict[str, Any]:
    config = load_airflow_config(workspace_root)
    target = validate_target(config, preflight["target"])
    retraining_id = validate_cli_identifier(str(preflight["retraining_id"]), "retraining_id")
    run_dir = Path(str(preflight["run_dir"]))
    ml_python = resolve_ml_python(workspace_root)

    proc = _run_ml_subprocess(
        ml_python,
        target.project_root,
        target.tracking_uri,
        "src.manage_registry",
        [
            "--project-root",
            str(target.project_root),
            "--tracking-uri",
            target.tracking_uri,
            "register-candidate",
            "--retraining-id",
            retraining_id,
        ],
    )
    if proc.returncode != 0:
        raise classify_subprocess_failure(
            "manage_registry register-candidate",
            proc.returncode,
            proc.stderr,
            proc.stdout,
            default_transient=True,
        )
    result = _parse_last_json_line(proc.stdout, "manage_registry register-candidate")
    operation_id = validate_cli_identifier(str(result.get("operation_id", "")), "operation_id")
    op_file = target.project_root / "reports/registry/registration" / f"{operation_id}.json"
    if not op_file.is_file():
        raise FatalOrchestrationError(f"Missing per-operation registration receipt: {op_file}")
    persisted = read_json_object(op_file)
    if persisted != result or persisted.get("retraining_id") != retraining_id:
        raise FatalOrchestrationError("Registration stdout disagrees with operation receipt")

    atomic_write_json(run_dir / "registration_result.json", persisted)
    status = persisted.get("status")
    if status == "rejected":
        return validate_xcom_metadata(
            {
                "operation_id": operation_id,
                "status": "rejected",
                "reason": persisted.get("reason"),
            }
        )
    if status not in ("completed", "reused"):
        raise TransientOrchestrationError(persisted.get("reason") or f"Unexpected status: {status}")

    after = persisted["after"]
    candidate = persisted["candidate"]
    expected_prod = preflight["registry_before"]["production"]
    actual_prod = after.get("production", {})
    if (
        actual_prod.get("version") != expected_prod["version"]
        or actual_prod.get("model_sha256") != expected_prod["model_sha256"]
        or after.get("aliases", {}).get("champion") != expected_prod["version"]
        or candidate.get("stage") != "Staging"
        or candidate.get("status") != "READY"
        or after.get("aliases", {}).get("challenger") != candidate.get("version")
        or candidate.get("model_sha256") != training.get("mlflow_model_sha256")
    ):
        raise FatalOrchestrationError("Post-registration Registry state verification failed")

    compact = {
        "operation_id": operation_id,
        "status": status,
        "candidate_version": str(candidate["version"]),
        "challenger_alias": after["aliases"]["challenger"],
        "candidate_run_id": str(candidate["run_id"]),
        "model_sha256": str(candidate["model_sha256"]),
        "after": {
            "aliases": after["aliases"],
            "production": {
                "version": actual_prod["version"],
                "stage": actual_prod["stage"],
                "status": actual_prod["status"],
                "run_id": actual_prod["run_id"],
                "model_sha256": actual_prod["model_sha256"],
            },
            "staging": [
                {
                    "version": str(item["version"]),
                    "stage": item["stage"],
                    "status": item["status"],
                    "run_id": item["run_id"],
                }
                for item in after.get("staging", [])
            ],
        },
    }
    return validate_xcom_metadata(compact)


def finalize_run_report(
    *,
    workspace_root: Path,
    dag_id: str,
    airflow_run_id: str,
    scenario: object,
    target_name: object,
    task_states: Mapping[str, str],
    preflight: Mapping[str, Any] | None,
    monitoring: Mapping[str, Any] | None,
    training: Mapping[str, Any] | None,
    validation: Mapping[str, Any] | None,
    registration: Mapping[str, Any] | None,
    business_status: str,
    reason: str | None = None,
) -> dict[str, Any]:
    config = load_airflow_config(workspace_root)
    valid_scenario = (
        str(scenario) if str(scenario) in config.allowed_scenarios else config.default_scenario
    )
    target = (
        config.targets[str(target_name)]
        if str(target_name) in config.targets
        else config.targets[config.default_target]
    )
    identifiers: RunIdentifiers = derive_run_identifiers(dag_id, airflow_run_id)
    run_dir = target.airflow_runs_dir / identifiers.pipeline_run_id
    started_at = (preflight or {}).get("started_at")
    report = build_final_report(
        identifiers=identifiers,
        scenario=valid_scenario,
        target=target.name,
        started_at=str(started_at) if started_at else None,
        finished_at=datetime.now(UTC).isoformat(),
        task_states=task_states,
        preflight=preflight,
        monitoring=monitoring,
        training=training,
        validation=validation,
        registration=registration,
        business_status=business_status,
        reason=reason,
    )
    atomic_write_json(run_dir / "report.json", report)
    return validate_xcom_metadata(
        {
            "pipeline_run_id": identifiers.pipeline_run_id,
            "business_status": business_status,
            "report_path": str(run_dir / "report.json"),
        }
    )
