"""Интеграционные тесты выполнения Airflow DAG на изолированной временной базе SQLite."""

from __future__ import annotations

import importlib
import json
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("airflow")


@pytest.fixture
def isolated_airflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, Any]]:
    airflow_home = tmp_path / "airflow_home"
    airflow_home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "config").mkdir()
    cfg = json.loads((Path(__file__).resolve().parents[1] / "config/airflow.json").read_bytes())
    cfg["retry_delay_seconds"] = 0
    cfg["targets"]["workspace"] = {
        "project_root": ".",
        "tracking_uri": "http://127.0.0.1:5999",
        "airflow_runs_dir": "reports/airflow/runs",
    }
    cfg["targets"]["demo"] = {
        "project_root": "demo_repo",
        "tracking_uri": "http://127.0.0.1:5998",
        "airflow_runs_dir": "demo_repo/reports/airflow/runs",
    }
    (workspace / "config/airflow.json").write_text(json.dumps(cfg))
    for sub in ("drift.json", "automl.json", "registry.json"):
        (workspace / "config" / sub).write_bytes(
            (Path(__file__).resolve().parents[1] / "config" / sub).read_bytes()
        )
    (workspace / "data/processed/bank-marketing").mkdir(parents=True)
    for name in (
        "split_manifest.json",
        "schema.json",
        "historical_train.csv",
        "reference.csv",
        "new_data_pool.csv",
        "validation.csv",
    ):
        (workspace / "data/processed/bank-marketing" / name).write_text("stub\n")
    (workspace / "data/drift/no_drift").mkdir(parents=True)
    (workspace / "data/drift/contact_drift").mkdir(parents=True)
    (workspace / "data/drift/reference_profile.json").write_text("{}")
    (workspace / "data/drift/no_drift/current_features.csv").write_text("stub\n")
    (workspace / "data/drift/contact_drift/current_features.csv").write_text("stub\n")

    monkeypatch.setenv("AIRFLOW_HOME", str(airflow_home))
    monkeypatch.setenv("AIRFLOW__CORE__EXECUTOR", "SequentialExecutor")
    monkeypatch.setenv(
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN", f"sqlite:///{airflow_home}/airflow.db"
    )
    monkeypatch.setenv("AIRFLOW__CORE__LOAD_EXAMPLES", "false")
    monkeypatch.setenv("AIRFLOW_BANK_ROOT", str(workspace))

    from airflow.utils import db

    db.resetdb()
    import dags.bank_marketing_retraining as dag_mod

    importlib.reload(dag_mod)
    yield workspace, dag_mod


def _patch_ml_environment(
    monkeypatch: pytest.MonkeyPatch,
    workspace: Path,
    *,
    existing_staging: dict[str, Any] | None = None,
    monitoring_error: bool = False,
    reject_candidate: bool = False,
) -> dict[str, int]:
    from orchestration.contracts import atomic_write_json

    fp = "e9a65db7fbf2a6abc672cd8a870c8e8f4940ff0fa1c33a63df8f6b9810f490f2"
    calls = {"train": 0, "register": 0}
    monkeypatch.setattr(
        "orchestration.tasks.resolve_ml_python", lambda *_: Path("/usr/bin/python3")
    )
    monkeypatch.setattr("orchestration.tasks._check_mlflow_health", lambda *_: None)
    monkeypatch.setattr(
        "orchestration.tasks._check_ml_versions",
        lambda *_: {"python": "3.11.18", "mlflow": "2.17.2", "pycaret": "3.3.2"},
    )

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert "holdout" not in " ".join(cmd)
        assert not kwargs.get("shell", False)
        mod = cmd[2]
        if mod == "src.manage_registry" and "list" in cmd:
            versions: list[dict[str, Any]] = [
                {
                    "version": "1",
                    "stage": "Production",
                    "status": "READY",
                    "run_id": "prod_run",
                    "tags": {"data_fingerprint": fp},
                }
            ]
            aliases = {"champion": "1"}
            if existing_staging is not None:
                versions.append(existing_staging)
                if existing_staging.get("alias", True):
                    aliases["challenger"] = existing_staging["version"]
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps(
                    {
                        "model_name": "bank-marketing-response",
                        "versions": versions,
                        "aliases": aliases,
                    }
                ),
                "",
            )
        if mod == "src.manage_registry" and "verify" in cmd:
            ver = cmd[-1]
            sha = "a" * 64 if ver == "1" else "b" * 64
            stage = "Production" if ver == "1" else "Staging"
            tags = existing_staging["tags"] if ver != "1" and existing_staging else {}
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps(
                    {
                        "status": "completed",
                        "verified": {
                            "version": ver,
                            "stage": stage,
                            "status": "READY",
                            "run_id": "prod_run" if ver == "1" else "cand_run",
                            "model_sha256": sha,
                            "tags": tags,
                        },
                    }
                ),
                "",
            )
        if mod == "src.monitor_drift":
            if monitoring_error:
                return subprocess.CompletedProcess(cmd, 1, "", "corrupted window fixture")
            scenario = cmd[cmd.index("check") + 1]
            check_id = cmd[cmd.index("--check-id") + 1]
            out_path = Path(cmd[cmd.index("--decision-out") + 1])
            retraining = scenario == "contact_drift"
            atomic_write_json(
                out_path,
                {
                    "check_id": check_id,
                    "scenario": scenario,
                    "status": "ok_drift" if retraining else "ok_no_drift",
                    "dataset_fingerprint": fp,
                    "current_window_fingerprint": "c" * 64,
                    "retraining_required": retraining,
                    "max_psi": 0.416 if retraining else 0.008,
                    "drifted_features": ["contact", "month"] if retraining else [],
                },
            )
            return subprocess.CompletedProcess(cmd, 0, "{}", "")
        if mod == "src.train_candidate":
            calls["train"] += 1
            ret_id = cmd[cmd.index("--retraining-id") + 1]
            chk_id = cmd[cmd.index("--expected-check-id") + 1]
            att_dir = workspace / "reports/retraining" / ret_id / ("d" * 32)
            receipt = {
                "status": "completed",
                "retraining_id": ret_id,
                "attempt_id": "d" * 32,
                "check_id": chk_id,
                "reports": str(att_dir.relative_to(workspace)),
                "eligible_for_staging": not reject_candidate,
                "serving": {
                    "serving_run_id": "e" * 32,
                    "model_uri": "runs:/" + ("e" * 32) + "/serving_model",
                    "mlflow_model_sha256": "b" * 64,
                },
            }
            atomic_write_json(
                workspace / "reports/retraining" / ret_id / "execution_result.json", receipt
            )
            atomic_write_json(workspace / "reports/retraining" / ret_id / "completed.json", receipt)
            atomic_write_json(
                att_dir / "training_manifest.json", {"current_window_fingerprint": "c" * 64}
            )
            atomic_write_json(
                att_dir / "production_snapshot.json", {"version": "1", "model_sha256": "a" * 64}
            )
            return subprocess.CompletedProcess(cmd, 0, "{}", "")
        if mod == "src.manage_registry" and "review-candidate" in cmd:
            if reject_candidate:
                return subprocess.CompletedProcess(
                    cmd, 0, json.dumps({"status": "rejected", "reason": "f1_below_baseline"}), ""
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps(
                    {
                        "status": "completed",
                        "eligible_for_staging": True,
                        "baseline_version": "1",
                        "candidate_run_id": "e" * 32,
                        "validation": {"A": {"f1": 0.42}, "B": {"f1": 0.46}},
                    }
                ),
                "",
            )
        if mod == "src.manage_registry" and "register-candidate" in cmd:
            calls["register"] += 1
            ret_id = cmd[cmd.index("--retraining-id") + 1]
            op_id = "op-001"
            reg = {
                "operation_id": op_id,
                "retraining_id": ret_id,
                "status": "completed",
                "candidate": {
                    "version": "2",
                    "stage": "Staging",
                    "status": "READY",
                    "run_id": "e" * 32,
                    "model_sha256": "b" * 64,
                },
                "after": {
                    "aliases": {"champion": "1", "challenger": "2"},
                    "production": {
                        "version": "1",
                        "stage": "Production",
                        "status": "READY",
                        "run_id": "prod_run",
                        "model_sha256": "a" * 64,
                    },
                    "staging": [
                        {"version": "2", "stage": "Staging", "status": "READY", "run_id": "e" * 32}
                    ],
                },
            }
            atomic_write_json(workspace / "reports/registry/registration" / f"{op_id}.json", reg)
            return subprocess.CompletedProcess(cmd, 0, json.dumps(reg), "")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr("orchestration.tasks.subprocess.run", fake_run)
    return calls


def test_airflow_dag_runs_all_business_branches_and_failure(
    isolated_airflow: tuple[Path, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from orchestration.contracts import derive_run_identifiers

    workspace, dag_mod = isolated_airflow
    dag = dag_mod.dag

    # 1. no_drift -> train_candidate & register_candidate skipped, final report no_drift
    calls = _patch_ml_environment(monkeypatch, workspace)
    dr1 = dag.test(
        execution_date=datetime(2026, 12, 7, 3, 0, tzinfo=UTC), run_conf={"scenario": "no_drift"}
    )
    assert dr1.state == "success"
    assert calls == {"train": 0, "register": 0}
    states1 = {ti.task_id: ti.state for ti in dr1.get_task_instances()}
    assert states1["train_candidate"] == "skipped" and states1["register_candidate"] == "skipped"
    ids1 = derive_run_identifiers(dag.dag_id, dr1.run_id)
    assert (
        json.loads(
            (workspace / "reports/airflow/runs" / ids1.pipeline_run_id / "report.json").read_bytes()
        )["business_status"]
        == "no_drift"
    )

    # 2. contact_drift without Staging -> full retraining and Staging registration
    calls = _patch_ml_environment(monkeypatch, workspace)
    dr2 = dag.test(
        execution_date=datetime(2026, 12, 8, 3, 0, tzinfo=UTC),
        run_conf={"scenario": "contact_drift"},
    )
    assert dr2.state == "success"
    assert calls == {"train": 1, "register": 1}
    ids2 = derive_run_identifiers(dag.dag_id, dr2.run_id)
    assert (
        json.loads(
            (workspace / "reports/airflow/runs" / ids2.pipeline_run_id / "report.json").read_bytes()
        )["business_status"]
        == "candidate_registered"
    )

    # 3. contact_drift with prior Staging -> awaiting_ab (no retraining)
    calls = _patch_ml_environment(
        monkeypatch,
        workspace,
        existing_staging={
            "version": "2",
            "stage": "Staging",
            "status": "READY",
            "run_id": "prev",
            "tags": {"retraining_id": "prev-cycle"},
        },
    )
    dr3 = dag.test(
        execution_date=datetime(2026, 12, 9, 3, 0, tzinfo=UTC),
        run_conf={"scenario": "contact_drift"},
    )
    assert dr3.state == "success"
    assert calls == {"train": 0, "register": 0}
    ids3 = derive_run_identifiers(dag.dag_id, dr3.run_id)
    assert (
        json.loads(
            (workspace / "reports/airflow/runs" / ids3.pipeline_run_id / "report.json").read_bytes()
        )["business_status"]
        == "awaiting_ab"
    )

    # 4. contact_drift rejected candidate -> business status candidate_rejected, register skipped
    calls = _patch_ml_environment(monkeypatch, workspace, reject_candidate=True)
    dr4 = dag.test(
        execution_date=datetime(2026, 12, 10, 3, 0, tzinfo=UTC),
        run_conf={"scenario": "contact_drift"},
    )
    assert dr4.state == "success"
    assert calls == {"train": 1, "register": 0}
    states4 = {ti.task_id: ti.state for ti in dr4.get_task_instances()}
    assert (
        states4["record_candidate_rejected"] == "success"
        and states4["register_candidate"] == "skipped"
    )

    # 5. Monitoring failure -> DAG Run fails (finalize_report does NOT mask failure)
    calls = _patch_ml_environment(monkeypatch, workspace, monitoring_error=True)
    dr5 = dag.test(
        execution_date=datetime(2026, 12, 11, 3, 0, tzinfo=UTC), run_conf={"scenario": "no_drift"}
    )
    assert dr5.state == "failed"
    assert calls == {"train": 0, "register": 0}
    ids5 = derive_run_identifiers(dag.dag_id, dr5.run_id)
    assert (
        json.loads(
            (workspace / "reports/airflow/runs" / ids5.pipeline_run_id / "report.json").read_bytes()
        )["business_status"]
        == "failed"
    )

    # 6. Partial Staging from THIS SAME cycle without challenger alias -> continues safely
    exec_dt6 = datetime(2026, 12, 12, 3, 0, tzinfo=UTC)
    expected_run_id = f"manual__{exec_dt6.isoformat()}"
    ids6 = derive_run_identifiers(dag.dag_id, expected_run_id)
    calls = _patch_ml_environment(
        monkeypatch,
        workspace,
        existing_staging={
            "version": "2",
            "stage": "Staging",
            "status": "READY",
            "run_id": "e" * 32,
            "alias": False,
            "tags": {"retraining_id": ids6.retraining_id},
        },
    )
    dr6 = dag.test(execution_date=exec_dt6, run_conf={"scenario": "contact_drift"})
    assert dr6.state == "success"
    assert calls == {"train": 1, "register": 1}

    # 7. contact_drift after completed inconclusive Stage 9 A/B -> candidate_retained
    from orchestration.contracts import atomic_write_json

    atomic_write_json(
        workspace / "reports/ab/evaluation/ab-eval-stage9-50-50/release_decision.json",
        {
            "experiment_id": "ab-eval-stage9-50-50",
            "production_version": "1",
            "candidate_version": "2",
            "production_sha256": "a" * 64,
            "candidate_sha256": "b" * 64,
            "verdict": "inconclusive",
            "decision_status": "candidate_retained_awaiting_operator_decision",
            "promote_allowed": False,
        },
    )
    calls = _patch_ml_environment(
        monkeypatch,
        workspace,
        existing_staging={
            "version": "2",
            "stage": "Staging",
            "status": "READY",
            "run_id": "cand_run",
            "tags": {"retraining_id": "stage5-main"},
        },
    )
    dr7 = dag.test(
        execution_date=datetime(2026, 12, 13, 3, 0, tzinfo=UTC),
        run_conf={"scenario": "contact_drift"},
    )
    assert dr7.state == "success"
    assert calls == {"train": 0, "register": 0}
    ids7 = derive_run_identifiers(dag.dag_id, dr7.run_id)
    report7 = json.loads(
        (workspace / "reports/airflow/runs" / ids7.pipeline_run_id / "report.json").read_bytes()
    )
    assert report7["business_status"] == "candidate_retained"
    assert report7["reason"] == "ab_evaluation_inconclusive_candidate_retained"
