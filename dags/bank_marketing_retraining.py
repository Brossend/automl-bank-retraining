"""Airflow DAG автоматического мониторинга Data Drift, переобучения и регистрации."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.models.param import Param
from airflow.operators.python import BranchPythonOperator, PythonOperator

WORKSPACE_ROOT = Path(
    os.environ.get("AIRFLOW_BANK_ROOT", str(Path(__file__).resolve().parents[1]))
).resolve()
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from orchestration.config import ConfigurationError, load_airflow_config  # noqa: E402
from orchestration.tasks import (  # noqa: E402
    FatalOrchestrationError,
    choose_drift_branch,
    finalize_run_report,
    preflight_checks,
    run_candidate_registration,
    run_candidate_training,
    run_drift_monitoring,
    validate_candidate_branch,
)

CONFIG = load_airflow_config(WORKSPACE_ROOT)

DAG_DOC_MD = """
### Пайплайн `bank_marketing_retraining`

Автоматизирует проверку Data Drift (PSI по 15 модельным признакам), воспроизводимое
переобучение кандидата в PyCaret, проверку качества и идемпотентную регистрацию в
MLflow Model Registry (`Staging`, алиас `challenger`).

- **Расписание:** `0 3 * * *` (UTC), `catchup=False`, `max_active_runs=1`.
- **Важное ограничение учебного запуска:** плановый запуск ежедневно проверяет
  исторически подготовленный replay-сценарий `no_drift`, а не реальные поступающие
  банковские звонки.
- **Ручной запуск:** позволяет выбрать `scenario` (`no_drift` или `contact_drift`) и
  `target` (`workspace` на MLflow `:5000` или изолированное демо-окружение `demo` на `:5001`).
- **Политика Staging:** если валидный кандидат уже ожидает A/B-теста от предыдущего цикла,
  новое обучение не запускается (`awaiting_ab`), а при завершении A/B-теста со статусом
  `inconclusive` или `retain_production` цикл фиксирует статус `candidate_retained` /
  `awaiting_operator_decision` без архивирования Staging-модели и без запуска нового обучения.
- **Граница этапов:** promotion в `Production`, Flask A/B Router и статистический A/B-анализ
  на данном этапе не выполняются.
"""


def _params_from_context(context: dict[str, Any]) -> tuple[str, str]:
    params = context.get("params") or {}
    dag_run = context.get("dag_run")
    conf = (dag_run.conf if dag_run and dag_run.conf else {}) or {}
    scenario = str(conf.get("scenario", params.get("scenario", CONFIG.default_scenario)))
    target = str(conf.get("target", params.get("target", CONFIG.default_target)))
    return scenario, target


def _run_ids(context: dict[str, Any]) -> tuple[str, str]:
    dag_id = str(context["dag"].dag_id)
    run_id = str(context["dag_run"].run_id)
    return dag_id, run_id


def _task_states_map(context: dict[str, Any]) -> dict[str, str]:
    dag_run = context.get("dag_run")
    if dag_run is None:
        return {}
    return {
        str(ti.task_id): str(ti.state)
        for ti in dag_run.get_task_instances()
        if str(ti.task_id) != "finalize_report"
    }


def _op_preflight(**context: Any) -> dict[str, Any]:
    dag_id, run_id = _run_ids(context)
    scenario, target = _params_from_context(context)
    try:
        return preflight_checks(
            workspace_root=WORKSPACE_ROOT,
            dag_id=dag_id,
            airflow_run_id=run_id,
            scenario=scenario,
            target_name=target,
        )
    except (FatalOrchestrationError, ConfigurationError) as exc:
        raise AirflowFailException(str(exc)) from exc


def _op_monitor(**context: Any) -> dict[str, Any]:
    ti = context["ti"]
    preflight = ti.xcom_pull(task_ids="preflight_checks")
    try:
        return run_drift_monitoring(workspace_root=WORKSPACE_ROOT, preflight=preflight)
    except (FatalOrchestrationError, ConfigurationError) as exc:
        raise AirflowFailException(str(exc)) from exc


def _op_drift_branch(**context: Any) -> str:
    ti = context["ti"]
    preflight = ti.xcom_pull(task_ids="preflight_checks")
    monitoring = ti.xcom_pull(task_ids="monitor_drift")
    return choose_drift_branch(preflight=preflight, monitoring=monitoring)


def _op_record_no_drift(**context: Any) -> dict[str, Any]:
    monitoring = context["ti"].xcom_pull(task_ids="monitor_drift")
    return {
        "business_status": "no_drift",
        "reason": "max_psi_below_threshold",
        "max_psi": monitoring.get("max_psi"),
    }


def _op_record_awaiting_ab(**context: Any) -> dict[str, Any]:
    preflight = context["ti"].xcom_pull(task_ids="preflight_checks")
    staging = preflight.get("existing_staging") or {}
    return {
        "business_status": "awaiting_ab",
        "waiting_candidate_version": staging.get("version"),
        "waiting_retraining_id": staging.get("retraining_id"),
        "reason": "existing_staging_candidate_awaiting_ab",
    }


def _op_record_candidate_retained(**context: Any) -> dict[str, Any]:
    preflight = context["ti"].xcom_pull(task_ids="preflight_checks")
    staging = preflight.get("existing_staging") or {}
    completed_ab = preflight.get("completed_ab_evaluation") or {}
    verdict = str(completed_ab.get("verdict") or "inconclusive")
    reason = (
        "ab_evaluation_inconclusive_candidate_retained"
        if verdict == "inconclusive"
        else "ab_evaluation_retained_production_candidate_kept"
    )
    return {
        "business_status": "candidate_retained",
        "waiting_candidate_version": staging.get("version"),
        "experiment_id": completed_ab.get("experiment_id"),
        "verdict": verdict,
        "next_step": completed_ab.get("next_step", "awaiting_operator_decision"),
        "reason": reason,
    }


def _op_train_candidate(**context: Any) -> dict[str, Any]:
    ti = context["ti"]
    preflight = ti.xcom_pull(task_ids="preflight_checks")
    monitoring = ti.xcom_pull(task_ids="monitor_drift")
    try:
        return run_candidate_training(
            workspace_root=WORKSPACE_ROOT,
            preflight=preflight,
            monitoring=monitoring,
        )
    except (FatalOrchestrationError, ConfigurationError) as exc:
        raise AirflowFailException(str(exc)) from exc


def _op_validate_candidate(**context: Any) -> str:
    ti = context["ti"]
    preflight = ti.xcom_pull(task_ids="preflight_checks")
    try:
        branch, review = validate_candidate_branch(
            workspace_root=WORKSPACE_ROOT,
            preflight=preflight,
        )
    except (FatalOrchestrationError, ConfigurationError) as exc:
        raise AirflowFailException(str(exc)) from exc
    ti.xcom_push(key="validation_review", value=review)
    return branch


def _op_record_rejected(**context: Any) -> dict[str, Any]:
    review = context["ti"].xcom_pull(task_ids="validate_candidate", key="validation_review") or {}
    return {
        "business_status": "candidate_rejected",
        "reason": review.get("reason", "candidate_failed_staging_criteria"),
    }


def _op_register_candidate(**context: Any) -> dict[str, Any]:
    ti = context["ti"]
    preflight = ti.xcom_pull(task_ids="preflight_checks")
    training = ti.xcom_pull(task_ids="train_candidate")
    try:
        return run_candidate_registration(
            workspace_root=WORKSPACE_ROOT,
            preflight=preflight,
            training=training,
        )
    except (FatalOrchestrationError, ConfigurationError) as exc:
        raise AirflowFailException(str(exc)) from exc


def _op_finalize_report(**context: Any) -> dict[str, Any]:
    ti = context["ti"]
    dag_id, run_id = _run_ids(context)
    scenario, target = _params_from_context(context)
    preflight = ti.xcom_pull(task_ids="preflight_checks")
    monitoring = ti.xcom_pull(task_ids="monitor_drift")
    training = ti.xcom_pull(task_ids="train_candidate")
    validation = ti.xcom_pull(task_ids="validate_candidate", key="validation_review")
    registration = ti.xcom_pull(task_ids="register_candidate")
    task_states = _task_states_map(context)

    reason: str | None = None
    if task_states.get("record_no_drift") == "success":
        outcome = ti.xcom_pull(task_ids="record_no_drift") or {}
        business_status = "no_drift"
        reason = outcome.get("reason")
    elif task_states.get("record_awaiting_ab") == "success":
        outcome = ti.xcom_pull(task_ids="record_awaiting_ab") or {}
        business_status = "awaiting_ab"
        reason = outcome.get("reason")
    elif task_states.get("record_candidate_retained") == "success":
        outcome = ti.xcom_pull(task_ids="record_candidate_retained") or {}
        business_status = "candidate_retained"
        reason = outcome.get("reason")
    elif task_states.get("record_candidate_rejected") == "success":
        outcome = ti.xcom_pull(task_ids="record_candidate_rejected") or {}
        business_status = "candidate_rejected"
        reason = outcome.get("reason")
    elif registration and registration.get("status") == "rejected":
        business_status = "candidate_rejected"
        reason = registration.get("reason")
    else:
        business_status = "candidate_registered"

    return finalize_run_report(
        workspace_root=WORKSPACE_ROOT,
        dag_id=dag_id,
        airflow_run_id=run_id,
        scenario=scenario,
        target_name=target,
        task_states=task_states,
        preflight=preflight,
        monitoring=monitoring,
        training=training,
        validation=validation,
        registration=registration,
        business_status=business_status,
        reason=reason,
    )


def _dag_failure_callback(context: dict[str, Any]) -> None:
    ti = context.get("ti")
    dag_id, run_id = _run_ids(context)
    scenario, target = _params_from_context(context)
    preflight = ti.xcom_pull(task_ids="preflight_checks") if ti else None
    monitoring = ti.xcom_pull(task_ids="monitor_drift") if ti else None
    training = ti.xcom_pull(task_ids="train_candidate") if ti else None
    validation = (
        ti.xcom_pull(task_ids="validate_candidate", key="validation_review") if ti else None
    )
    registration = ti.xcom_pull(task_ids="register_candidate") if ti else None
    exc = context.get("exception")
    finalize_run_report(
        workspace_root=WORKSPACE_ROOT,
        dag_id=dag_id,
        airflow_run_id=run_id,
        scenario=scenario,
        target_name=target,
        task_states=_task_states_map(context),
        preflight=preflight,
        monitoring=monitoring,
        training=training,
        validation=validation,
        registration=registration,
        business_status="failed",
        reason=str(exc) if exc else "DAG run failed",
    )


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": CONFIG.retries,
    "retry_delay": timedelta(seconds=CONFIG.retry_delay_seconds),
    "execution_timeout": timedelta(seconds=CONFIG.execution_timeout_seconds),
}

with DAG(
    dag_id=CONFIG.dag_id,
    description=(
        "Автоматическое обнаружение Data Drift, переобучение и регистрация кандидата "
        "Bank Marketing."
    ),
    default_args=default_args,
    schedule=CONFIG.schedule,
    start_date=datetime.fromisoformat(CONFIG.start_date),
    catchup=CONFIG.catchup,
    max_active_runs=CONFIG.max_active_runs,
    dagrun_timeout=timedelta(seconds=CONFIG.dagrun_timeout_seconds),
    tags=["bank-marketing", "mlops", "retraining"],
    doc_md=DAG_DOC_MD,
    on_failure_callback=_dag_failure_callback,
    params={
        "scenario": Param(
            default=CONFIG.default_scenario,
            type="string",
            enum=list(CONFIG.allowed_scenarios),
            description="Сценарий проверки дрифта (по расписанию: исторический replay no_drift).",
        ),
        "target": Param(
            default=CONFIG.default_target,
            type="string",
            enum=list(CONFIG.targets.keys()),
            description="Целевой контур: workspace (MLflow :5000) или изолированный demo (:5001).",
        ),
    },
) as dag:
    t_preflight = PythonOperator(task_id="preflight_checks", python_callable=_op_preflight)
    t_monitor = PythonOperator(task_id="monitor_drift", python_callable=_op_monitor)
    t_drift_branch = BranchPythonOperator(
        task_id="evaluate_drift_branch", python_callable=_op_drift_branch
    )
    t_no_drift = PythonOperator(task_id="record_no_drift", python_callable=_op_record_no_drift)
    t_awaiting_ab = PythonOperator(
        task_id="record_awaiting_ab", python_callable=_op_record_awaiting_ab
    )
    t_candidate_retained = PythonOperator(
        task_id="record_candidate_retained", python_callable=_op_record_candidate_retained
    )
    t_train = PythonOperator(task_id="train_candidate", python_callable=_op_train_candidate)
    t_validate = BranchPythonOperator(
        task_id="validate_candidate", python_callable=_op_validate_candidate
    )
    t_rejected = PythonOperator(
        task_id="record_candidate_rejected", python_callable=_op_record_rejected
    )
    t_register = PythonOperator(
        task_id="register_candidate", python_callable=_op_register_candidate
    )
    t_finalize = PythonOperator(
        task_id="finalize_report",
        python_callable=_op_finalize_report,
        trigger_rule="none_failed_min_one_success",
    )

    t_preflight >> t_monitor >> t_drift_branch
    t_drift_branch >> [t_no_drift, t_awaiting_ab, t_candidate_retained, t_train]
    t_train >> t_validate >> [t_register, t_rejected]
    [t_no_drift, t_awaiting_ab, t_candidate_retained, t_register, t_rejected] >> t_finalize
