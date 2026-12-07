"""Модульные тесты контрактов оркестрации без импорта Airflow и ML-библиотек."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from orchestration.config import ConfigurationError, load_airflow_config
from orchestration.contracts import (
    atomic_write_json,
    build_final_report,
    build_python_cli_args,
    derive_run_identifiers,
    validate_scenario,
    validate_target,
    validate_xcom_metadata,
)
from orchestration.tasks import (
    FatalOrchestrationError,
    TransientOrchestrationError,
    choose_drift_branch,
    classify_subprocess_failure,
    finalize_run_report,
    run_candidate_registration,
    run_candidate_training,
    run_drift_monitoring,
    validate_candidate_branch,
)


def _write_test_config(root: Path) -> None:
    (root / "config").mkdir(parents=True, exist_ok=True)
    raw = json.loads(Path("config/airflow.json").read_bytes())
    atomic_write_json(root / "config/airflow.json", raw)


def test_identifiers_are_deterministic_and_cli_safe() -> None:
    a1 = derive_run_identifiers("bank_marketing_retraining", "manual__2026-12-07T03:00:00+00:00")
    a2 = derive_run_identifiers("bank_marketing_retraining", "manual__2026-12-07T03:00:00+00:00")
    b = derive_run_identifiers("bank_marketing_retraining", "scheduled__2026-12-08T03:00:00+00:00")
    assert a1 == a2
    assert a1.pipeline_run_id != b.pipeline_run_id
    assert a1.check_id != b.check_id
    assert a1.retraining_id != b.retraining_id
    for value in (a1.pipeline_run_id, a1.check_id, a1.retraining_id):
        assert ":" not in value and "+" not in value and len(value) <= 32


def test_config_validation_and_target_isolation(tmp_path: Path) -> None:
    _write_test_config(tmp_path)
    config = load_airflow_config(tmp_path)
    assert validate_scenario(config, "no_drift") == "no_drift"
    assert validate_scenario(config, "contact_drift") == "contact_drift"
    with pytest.raises(ConfigurationError):
        validate_scenario(config, "malicious; rm -rf /")
    assert validate_target(config, "workspace").tracking_uri == "http://127.0.0.1:5000"
    assert validate_target(config, "demo").tracking_uri == "http://127.0.0.1:5001"
    with pytest.raises(ConfigurationError):
        validate_target(config, "prod_override")


def test_cli_builder_and_xcom_contract() -> None:
    cmd = build_python_cli_args(
        Path("/usr/bin/python3"),
        "src.monitor_drift",
        ["--check-id", "chk-123", "check", "no_drift"],
    )
    assert cmd == [
        "/usr/bin/python3",
        "-m",
        "src.monitor_drift",
        "--check-id",
        "chk-123",
        "check",
        "no_drift",
    ]
    with pytest.raises(ConfigurationError):
        build_python_cli_args(Path("relative/python"), "src.monitor_drift", [])
    with pytest.raises(ConfigurationError):
        build_python_cli_args(Path("/usr/bin/python3"), "src.monitor_drift;ls", [])
    with pytest.raises(ConfigurationError):
        build_python_cli_args(Path("/usr/bin/python3"), "src.monitor_drift", ["bad\narg"])
    with pytest.raises(ConfigurationError):
        validate_xcom_metadata({"blob": "x" * 40000})


def test_drift_branch_handles_no_drift_new_staging_and_same_cycle_retry() -> None:
    assert (
        choose_drift_branch(
            preflight={"retraining_id": "ret-1", "existing_staging": None},
            monitoring={"retraining_required": False},
        )
        == "record_no_drift"
    )
    assert (
        choose_drift_branch(
            preflight={"retraining_id": "ret-1", "existing_staging": None},
            monitoring={"retraining_required": True},
        )
        == "train_candidate"
    )
    assert (
        choose_drift_branch(
            preflight={
                "retraining_id": "ret-2",
                "existing_staging": {"version": "2", "retraining_id": "ret-1"},
            },
            monitoring={"retraining_required": True},
        )
        == "record_awaiting_ab"
    )
    assert (
        choose_drift_branch(
            preflight={
                "retraining_id": "ret-1",
                "existing_staging": {"version": "2", "retraining_id": "ret-1"},
            },
            monitoring={"retraining_required": True},
        )
        == "train_candidate"
    )


def test_monitoring_rejects_stale_check_id_and_error_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_test_config(tmp_path)
    config = load_airflow_config(tmp_path)
    run_dir = tmp_path / "reports/airflow/runs/run-1"
    preflight = {
        "scenario": "no_drift",
        "target": "workspace",
        "check_id": "chk-expected",
        "run_dir": str(run_dir),
    }
    monkeypatch.setattr(
        "orchestration.tasks.resolve_ml_python", lambda *_: Path("/usr/bin/python3")
    )

    def fake_ok(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        atomic_write_json(
            run_dir / "decision.json",
            {
                "check_id": "chk-stale",
                "scenario": "no_drift",
                "status": "ok_no_drift",
                "dataset_fingerprint": config.data_fingerprint,
                "current_window_fingerprint": "a" * 64,
                "retraining_required": False,
                "max_psi": 0.008,
            },
        )
        return subprocess.CompletedProcess(args[0], 0, "", "")

    monkeypatch.setattr("orchestration.tasks.subprocess.run", fake_ok)
    with pytest.raises(FatalOrchestrationError, match="Invalid monitoring decision"):
        run_drift_monitoring(workspace_root=tmp_path, preflight=preflight)

    def fake_error_status(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        atomic_write_json(
            run_dir / "decision.json",
            {
                "check_id": "chk-expected",
                "scenario": "no_drift",
                "status": "error",
                "dataset_fingerprint": config.data_fingerprint,
                "retraining_required": False,
            },
        )
        return subprocess.CompletedProcess(args[0], 0, "", "")

    monkeypatch.setattr("orchestration.tasks.subprocess.run", fake_error_status)
    with pytest.raises(FatalOrchestrationError, match="Invalid monitoring decision"):
        run_drift_monitoring(workspace_root=tmp_path, preflight=preflight)


def test_training_checks_window_and_production_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_test_config(tmp_path)
    monkeypatch.setattr(
        "orchestration.tasks.resolve_ml_python", lambda *_: Path("/usr/bin/python3")
    )
    monkeypatch.setattr(
        "orchestration.tasks.subprocess.run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "{}", ""),
    )
    retraining_id = "ret-abc"
    attempt_dir = tmp_path / "reports/retraining" / retraining_id / ("a" * 32)
    payload = {
        "status": "completed",
        "retraining_id": retraining_id,
        "attempt_id": "a" * 32,
        "check_id": "chk-abc",
        "reports": str(attempt_dir.relative_to(tmp_path)),
        "eligible_for_staging": True,
        "serving": {
            "serving_run_id": "b" * 32,
            "model_uri": "runs:/" + ("b" * 32) + "/serving_model",
            "mlflow_model_sha256": "c" * 64,
        },
    }
    atomic_write_json(
        tmp_path / "reports/retraining" / retraining_id / "execution_result.json", payload
    )
    atomic_write_json(tmp_path / "reports/retraining" / retraining_id / "completed.json", payload)
    atomic_write_json(
        attempt_dir / "training_manifest.json", {"current_window_fingerprint": "f" * 64}
    )
    atomic_write_json(
        attempt_dir / "production_snapshot.json",
        {"version": "1", "model_sha256": "d" * 64},
    )

    preflight = {
        "scenario": "contact_drift",
        "target": "workspace",
        "check_id": "chk-abc",
        "retraining_id": retraining_id,
        "run_dir": str(tmp_path / "reports/airflow/runs/run-1"),
        "registry_before": {"production": {"version": "1", "model_sha256": "d" * 64}},
    }
    with pytest.raises(FatalOrchestrationError, match="Current window fingerprint changed"):
        run_candidate_training(
            workspace_root=tmp_path,
            preflight=preflight,
            monitoring={
                "decision_path": str(tmp_path / "decision.json"),
                "current_window_fingerprint": "e" * 64,
            },
        )


def test_validation_and_registration_branches_and_final_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_test_config(tmp_path)
    monkeypatch.setattr(
        "orchestration.tasks.resolve_ml_python", lambda *_: Path("/usr/bin/python3")
    )
    run_dir = tmp_path / "reports/airflow/runs/run-1"
    preflight = {
        "scenario": "contact_drift",
        "target": "workspace",
        "check_id": "chk-1",
        "retraining_id": "ret-1",
        "run_dir": str(run_dir),
        "started_at": "2026-12-07T01:00:00+00:00",
        "registry_before": {
            "production": {
                "version": "1",
                "stage": "Production",
                "status": "READY",
                "run_id": "r1",
                "model_sha256": "a" * 64,
            },
            "staging": [],
        },
    }

    monkeypatch.setattr(
        "orchestration.tasks.subprocess.run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, json.dumps({"status": "rejected", "reason": "low_f1"}), ""
        ),
    )
    branch, review = validate_candidate_branch(workspace_root=tmp_path, preflight=preflight)
    assert branch == "record_candidate_rejected" and review["status"] == "rejected"

    op_id = "op-123"
    reg_payload = {
        "operation_id": op_id,
        "retraining_id": "ret-1",
        "status": "completed",
        "candidate": {
            "version": "2",
            "stage": "Staging",
            "status": "READY",
            "run_id": "r2",
            "model_sha256": "b" * 64,
        },
        "after": {
            "aliases": {"champion": "1", "challenger": "2"},
            "production": {
                "version": "1",
                "stage": "Production",
                "status": "READY",
                "run_id": "r1",
                "model_sha256": "a" * 64,
            },
            "staging": [{"version": "2", "stage": "Staging", "status": "READY", "run_id": "r2"}],
        },
    }
    atomic_write_json(tmp_path / "reports/registry/registration" / f"{op_id}.json", reg_payload)
    monkeypatch.setattr(
        "orchestration.tasks.subprocess.run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, json.dumps(reg_payload), ""),
    )
    reg = run_candidate_registration(
        workspace_root=tmp_path,
        preflight=preflight,
        training={"mlflow_model_sha256": "b" * 64},
    )
    assert reg["candidate_version"] == "2" and reg["challenger_alias"] == "2"

    final = finalize_run_report(
        workspace_root=tmp_path,
        dag_id="bank_marketing_retraining",
        airflow_run_id="manual__1",
        scenario="contact_drift",
        target_name="workspace",
        task_states={"preflight_checks": "success", "register_candidate": "success"},
        preflight=preflight,
        monitoring={
            "status": "ok_drift",
            "max_psi": 0.41,
            "drifted_features": ["contact"],
            "retraining_required": True,
            "current_window_fingerprint": "e" * 64,
        },
        training={
            "status": "completed",
            "attempt_id": "att",
            "reused": False,
            "eligible_for_staging": True,
            "serving_run_id": "r2",
            "model_uri": "runs:/r2/serving_model",
        },
        validation={
            "status": "completed",
            "eligible_for_staging": True,
            "baseline_version": "1",
            "validation": {},
        },
        registration=reg,
        business_status="candidate_registered",
    )
    report = json.loads(Path(final["report_path"]).read_bytes())
    assert report["business_status"] == "candidate_registered"
    assert report["mlflow_run_id"] == "r2"


def test_dynamic_algorithm_description_in_registry_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.registry_registration import ALGORITHM_LABELS, register_reviewed

    captured: dict[str, Any] = {}
    client = SimpleNamespace(
        search_model_versions=lambda *_: [],
        get_registered_model=lambda *_: SimpleNamespace(aliases={}),
        create_model_version=lambda *a, **kw: captured.update(kw) or SimpleNamespace(version="2"),
    )
    reviewed: Any = SimpleNamespace(
        receipt=SimpleNamespace(
            baseline={"version": "1", "model_sha256": "a" * 64},
            run_id="r2",
            retraining_id="ret-1",
            serving_sha="b" * 64,
            tags={"algorithm": "gbc"},
        ),
        artifact_source="mlflow-artifacts:/3/r2/artifacts/serving_model",
        evaluation=SimpleNamespace(
            candidate=SimpleNamespace(scores={"f1": 0.5, "roc_auc": 0.8, "recall": 0.6})
        ),
        baseline=None,
        serving=None,
    )
    monkeypatch.setattr(
        "src.registry_registration.production_snapshot", lambda *_: reviewed.receipt.baseline
    )
    monkeypatch.setattr("src.registry_registration.versions_for", lambda *_: [])
    monkeypatch.setattr("src.registry_registration.aliases_for", lambda *_: {})
    monkeypatch.setattr(
        "src.registry_registration.wait_ready",
        lambda *_: (_ for _ in ()).throw(RuntimeError("stop")),
    )

    manifest: Any = SimpleNamespace()
    with pytest.raises(RuntimeError, match="stop"):
        register_reviewed(client, manifest, reviewed, 10)
    assert f"Алгоритм {ALGORITHM_LABELS['gbc']}" in captured["description"]
    assert "LightGBM" not in captured["description"]


def test_build_final_report_rejects_invalid_status() -> None:
    ids = derive_run_identifiers("bank_marketing_retraining", "manual__x")
    with pytest.raises(ConfigurationError):
        build_final_report(
            identifiers=ids,
            scenario="no_drift",
            target="workspace",
            started_at=None,
            finished_at=None,
            task_states={},
            preflight=None,
            monitoring=None,
            training=None,
            validation=None,
            registration=None,
            business_status="unknown_status",
        )


def test_drift_branch_handles_completed_inconclusive_ab() -> None:
    assert (
        choose_drift_branch(
            preflight={
                "retraining_id": "ret-3",
                "existing_staging": {"version": "2", "retraining_id": "ret-1"},
                "completed_ab_evaluation": {
                    "experiment_id": "ab-eval-stage9-50-50",
                    "verdict": "inconclusive",
                    "next_step": "awaiting_operator_decision",
                },
            },
            monitoring={"retraining_required": True},
        )
        == "record_candidate_retained"
    )


def test_classify_subprocess_failure_distinguishes_fatal_and_transient() -> None:
    fatal_err = classify_subprocess_failure(
        "monitor_drift", 1, "SchemaError: Invalid column types", "", default_transient=True
    )
    assert isinstance(fatal_err, FatalOrchestrationError)

    transient_err = classify_subprocess_failure(
        "train_candidate",
        1,
        "requests.exceptions.ConnectionError: HTTP 503 Service Unavailable",
        "",
        default_transient=False,
    )
    assert isinstance(transient_err, TransientOrchestrationError)

    exit2_err = classify_subprocess_failure(
        "manage_registry", 2, "unrecognized argument", "", default_transient=True
    )
    assert isinstance(exit2_err, FatalOrchestrationError)
