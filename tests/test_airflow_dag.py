"""Тесты структуры, конфигурации и изоляции Airflow DAG (запуск в Airflow-окружении)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

airflow = pytest.importorskip("airflow")
from airflow.models import DagBag  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_dag_parses_without_errors_or_ml_imports() -> None:
    probe = (
        "import json, sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import dags.bank_marketing_retraining; "
        "ml = ('pycaret', 'lightgbm', 'sklearn', 'pandas', 'mlflow', 'numpy'); "
        "forbidden = [m for m in ml if m in sys.modules]; "
        "print(json.dumps({'forbidden': forbidden}))"
    )
    out = subprocess.check_output([sys.executable, "-c", probe], text=True)
    assert json.loads(out)["forbidden"] == []

    bag = DagBag(dag_folder=str(ROOT / "dags"), include_examples=False)
    assert bag.import_errors == {}
    assert "bank_marketing_retraining" in bag.dags


def test_dag_structure_schedule_params_and_acyclic() -> None:
    bag = DagBag(dag_folder=str(ROOT / "dags"), include_examples=False, read_dags_from_db=False)
    dag = bag.dags["bank_marketing_retraining"]
    assert dag is not None
    assert dag.schedule_interval == "0 3 * * *"
    assert dag.catchup is False
    assert dag.max_active_runs == 1
    assert dag.start_date == datetime(2026, 12, 1, 3, 0, tzinfo=UTC)
    assert set(dag.tags) == {"bank-marketing", "mlops", "retraining"}
    assert dag.doc_md and "replay" in dag.doc_md
    assert dag.default_args["retries"] == 1

    expected_tasks = {
        "preflight_checks",
        "monitor_drift",
        "evaluate_drift_branch",
        "record_no_drift",
        "record_awaiting_ab",
        "record_candidate_retained",
        "train_candidate",
        "validate_candidate",
        "record_candidate_rejected",
        "register_candidate",
        "finalize_report",
    }
    assert set(dag.task_ids) == expected_tasks
    assert dag.get_task("finalize_report").trigger_rule == "none_failed_min_one_success"
    assert [t.task_id for t in dag.topological_sort()]

    assert dag.get_task("preflight_checks").downstream_task_ids == {"monitor_drift"}
    assert dag.get_task("monitor_drift").downstream_task_ids == {"evaluate_drift_branch"}
    assert dag.get_task("evaluate_drift_branch").downstream_task_ids == {
        "record_no_drift",
        "record_awaiting_ab",
        "record_candidate_retained",
        "train_candidate",
    }
    assert dag.get_task("train_candidate").downstream_task_ids == {"validate_candidate"}
    assert dag.get_task("validate_candidate").downstream_task_ids == {
        "register_candidate",
        "record_candidate_rejected",
    }
    assert dag.get_task("finalize_report").upstream_task_ids == {
        "record_no_drift",
        "record_awaiting_ab",
        "record_candidate_retained",
        "register_candidate",
        "record_candidate_rejected",
    }

    scenario_param = dag.params.get_param("scenario")
    assert scenario_param.value == "no_drift"
    assert set(scenario_param.schema["enum"]) == {"no_drift", "contact_drift"}
    target_param = dag.params.get_param("target")
    assert target_param.value == "workspace"
    assert set(target_param.schema["enum"]) == {"workspace", "demo"}
