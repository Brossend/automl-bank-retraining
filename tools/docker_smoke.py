"""Сквозная проверка 8 интеграционных сценариев в изолированном Docker Compose контуре."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

EXPECTED_ML_VERSIONS = {
    "python": "3.11.18",
    "pycaret": "3.3.2",
    "mlflow": "2.17.2",
    "flask": "3.1.3",
    "scikit-learn": "1.4.2",
    "numpy": "1.26.4",
    "pandas": "2.1.4",
    "scipy": "1.11.4",
}


class SmokeFailure(RuntimeError):
    """Ошибка сквозного интеграционного прогона."""


def _run(cmd: list[str], *, check: bool = True, env: dict[str, str] | None = None) -> str:
    merged_env = {**os.environ, **(env or {})}
    proc = subprocess.run(cmd, env=merged_env, capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise SmokeFailure(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def _compose(project: str, *args: str, check: bool = True) -> str:
    return _run(["docker", "compose", "-p", project, *args], check=check)


def _exec(project: str, service: str, *cmd: str, check: bool = True) -> str:
    return _compose(project, "exec", "-T", service, *cmd, check=check)


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if payload is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = Request(url, data=body, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            if not raw.strip():
                return int(resp.status), {}
            try:
                return int(resp.status), json.loads(raw)
            except json.JSONDecodeError:
                return int(resp.status), {"raw": raw.strip()}
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return int(exc.code), parsed
    except (URLError, OSError) as exc:
        return 0, {"error": str(exc)}


def _wait_http_200(
    url: str, timeout_s: float = 120.0, *, headers: dict[str, str] | None = None
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status, body = _http_json(url, headers=headers, timeout=5.0)
        if status == 200:
            return body
        time.sleep(2.0)
    raise SmokeFailure(f"Timed out waiting for 200 OK from {url}")


def _airflow_auth_headers(project: str) -> dict[str, str]:
    pw = _exec(project, "airflow-webserver", "cat", "/opt/airflow/admin_password").strip()
    token = base64.b64encode(f"admin:{pw}".encode()).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def _wait_dag_run(
    airflow_url: str, headers: dict[str, str], dag_run_id: str, timeout_s: float = 480.0
) -> dict[str, Any]:
    url = f"{airflow_url}/api/v1/dags/bank_marketing_retraining/dagRuns/{dag_run_id}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status, data = _http_json(url, headers=headers, timeout=10.0)
        if status == 200 and data.get("state") in {"success", "failed"}:
            return data
        time.sleep(3.0)
    raise SmokeFailure(f"DAG run {dag_run_id} did not finish within {timeout_s}s")


def _trigger_dag(
    airflow_url: str,
    headers: dict[str, str],
    *,
    dag_run_id: str,
    scenario: str,
    target: str = "workspace",
) -> dict[str, Any]:
    # Ensure DAG is unpaused before triggering.
    _http_json(
        f"{airflow_url}/api/v1/dags/bank_marketing_retraining",
        method="PATCH",
        payload={"is_paused": False},
        headers=headers,
    )
    status, data = _http_json(
        f"{airflow_url}/api/v1/dags/bank_marketing_retraining/dagRuns",
        method="POST",
        payload={
            "dag_run_id": dag_run_id,
            "conf": {"scenario": scenario, "target": target},
        },
        headers=headers,
    )
    if status not in (200, 201):
        raise SmokeFailure(f"Failed to trigger DAG run {dag_run_id}: {status} {data}")
    return data


def _sanitize_compose_yaml(raw: str) -> str:
    sanitized = re.sub(
        r"(PASSWORD|SECRET_KEY|FERNET_KEY|TOKEN)\s*[:=]\s*\S+",
        r"\1: <REDACTED>",
        raw,
        flags=re.IGNORECASE,
    )
    return sanitized


def _sample_payload() -> dict[str, Any]:
    return {
        "age": 41,
        "job": "technician",
        "marital": "married",
        "education": "secondary",
        "default": "no",
        "balance": 1250,
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "may",
        "campaign": 2,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    }


def _collect_docker_stats(project: str) -> list[dict[str, Any]]:
    cids = [line.strip() for line in _compose(project, "ps", "-q").splitlines() if line.strip()]
    if not cids:
        return []
    out = _run(
        [
            "docker",
            "stats",
            "--no-stream",
            "--format",
            "{{json .}}",
            *cids,
        ]
    )
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="automl-bank-stage10-smoke")
    parser.add_argument("--mlflow-port", type=int, default=15000)
    parser.add_argument("--flask-port", type=int, default=18000)
    parser.add_argument("--airflow-port", type=int, default=18080)
    parser.add_argument("--image", default="automl-bank-retraining:stage10")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/integration"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/bank-marketing"))
    parser.add_argument("--keep-up", action="store_true")
    args = parser.parse_args()

    project = args.project
    mlflow_url = f"http://127.0.0.1:{args.mlflow_port}"
    flask_url = f"http://127.0.0.1:{args.flask_port}"
    airflow_url = f"http://127.0.0.1:{args.airflow_port}"
    reports_dir = args.reports_dir.resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)

    compose_env = {
        "COMPOSE_PROJECT_NAME": project,
        "MLFLOW_PORT": str(args.mlflow_port),
        "FLASK_PORT": str(args.flask_port),
        "AIRFLOW_PORT": str(args.airflow_port),
        "PROJECT_IMAGE": args.image,
    }
    os.environ.update(compose_env)

    scenarios: dict[str, Any] = {
        "project": project,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "ports": {
            "mlflow": args.mlflow_port,
            "flask": args.flask_port,
            "airflow": args.airflow_port,
        },
        "scenarios": {},
    }

    # Build info & sanitized compose config
    raw_cfg = _compose(project, "config")
    (reports_dir / "compose_config_sanitized.yaml").write_text(
        _sanitize_compose_yaml(raw_cfg) + "\n", encoding="utf-8"
    )
    img_inspect = json.loads(_run(["docker", "image", "inspect", args.image]))[0]
    _write_json(
        reports_dir / "docker_build.json",
        {
            "image": args.image,
            "image_id": img_inspect["Id"],
            "size_bytes": img_inspect["Size"],
            "size_gib": round(img_inspect["Size"] / (1024**3), 3),
            "architecture": img_inspect.get("Architecture"),
            "created": img_inspect.get("Created"),
        },
    )

    # Scenario 1: Clean deploy, healthchecks, exact versions & venv isolation
    t_up0 = time.monotonic()
    _compose(project, "up", "-d", "--wait")
    startup_seconds = round(time.monotonic() - t_up0, 2)

    mlflow_health = _wait_http_200(f"{mlflow_url}/health")
    flask_health = _wait_http_200(f"{flask_url}/health")
    airflow_health = _wait_http_200(f"{airflow_url}/health")
    _write_json(
        reports_dir / "healthchecks.json",
        {
            "startup_seconds": startup_seconds,
            "mlflow": {"status": 200, "body": mlflow_health},
            "flask": {"status": 200, "body": flask_health},
            "airflow": {"status": 200, "body": airflow_health},
        },
    )

    ml_probe = _exec(
        project,
        "flask-router",
        "/opt/venv/ml/bin/python",
        "-c",
        (
            "import json, platform, importlib.metadata as m; "
            "pkgs = ['pycaret','mlflow','flask','scikit-learn','numpy','pandas','scipy']; "
            "out = {'python': platform.python_version()}; "
            "out.update({p: m.version(p) for p in pkgs}); "
            "out['airflow_installed'] = any(d.metadata['Name'] == 'apache-airflow' "
            "for d in m.distributions()); "
            "print(json.dumps(out))"
        ),
    )
    ml_versions = json.loads(ml_probe)
    for k, expected in EXPECTED_ML_VERSIONS.items():
        if ml_versions.get(k) != expected:
            raise SmokeFailure(f"ML version mismatch for {k}: {ml_versions.get(k)} != {expected}")
    if ml_versions.get("airflow_installed"):
        raise SmokeFailure("apache-airflow must not be installed in /opt/venv/ml")

    af_probe = _exec(
        project,
        "airflow-scheduler",
        "/opt/venv/airflow/bin/python",
        "-c",
        (
            "import json, platform, importlib.metadata as m; "
            "names = {d.metadata['Name'].lower() for d in m.distributions()}; "
            "forbidden = sorted(names & {'pycaret','mlflow','scikit-learn','pandas','numpy'}); "
            "print(json.dumps({'python': platform.python_version(), "
            "'airflow': m.version('apache-airflow'), "
            "'forbidden_ml_installed': forbidden}))"
        ),
    )
    af_versions = json.loads(af_probe)
    if af_versions.get("python") != "3.11.18" or af_versions.get("airflow") != "2.11.2":
        raise SmokeFailure(f"Unexpected Airflow env versions: {af_versions}")
    if af_versions.get("forbidden_ml_installed"):
        raise SmokeFailure(f"Forbidden ML packages in Airflow venv: {af_versions}")

    _write_json(
        reports_dir / "service_versions.json",
        {"ml_venv": ml_versions, "airflow_venv": af_versions},
    )
    scenarios["scenarios"]["1_clean_deploy_and_versions"] = {
        "passed": True,
        "startup_seconds": startup_seconds,
        "ml_venv": ml_versions,
        "airflow_venv": af_versions,
    }

    # Scenario 2: Idempotent bootstrap + baseline v1 + single-model inference
    cache_arg: list[str] = []
    local_zip = args.cache_dir / "bank-marketing.zip"
    if local_zip.is_file():
        _exec(project, "airflow-scheduler", "mkdir", "-p", "/tmp/raw-cache")
        cid_sched = _compose(project, "ps", "-q", "airflow-scheduler").strip()
        _run(["docker", "cp", str(local_zip), f"{cid_sched}:/tmp/raw-cache/bank-marketing.zip"])
        cache_arg = ["--offline", "--cache-dir", "/tmp/raw-cache"]

    boot1_raw = _exec(
        project,
        "airflow-scheduler",
        "bash",
        "/app/scripts/bootstrap.sh",
        *cache_arg,
    )
    boot1 = json.loads(boot1_raw.splitlines()[-1])
    boot2_raw = _exec(
        project,
        "airflow-scheduler",
        "bash",
        "/app/scripts/bootstrap.sh",
        *cache_arg,
    )
    boot2 = json.loads(boot2_raw.splitlines()[-1])
    if boot2.get("data_preparation") != "reused" or boot2.get("baseline_model") != "reused":
        raise SmokeFailure(f"bootstrap.sh was not idempotent on second run: {boot2}")

    _exec(
        project,
        "flask-router",
        "/opt/venv/ml/bin/python",
        "-c",
        (
            "import json, pathlib; "
            f"pathlib.Path('/tmp/smoke_sample.json').write_text({json.dumps(_sample_payload())!r})"
        ),
    )
    inf_out = json.loads(
        _exec(
            project,
            "flask-router",
            "/opt/venv/ml/bin/python",
            "-m",
            "src.inference",
            "--version",
            "1",
            "--tracking-uri",
            "http://mlflow:5000",
            "--input",
            "/tmp/smoke_sample.json",
        ).splitlines()[-1]
    )
    if "prediction" not in inf_out or "probability_yes" not in inf_out:
        raise SmokeFailure(f"Unexpected baseline inference output: {inf_out}")
    scenarios["scenarios"]["2_bootstrap_and_baseline"] = {
        "passed": True,
        "first_run": boot1,
        "second_idempotent_run": boot2,
        "baseline_inference": inf_out,
    }

    # Scenario 3: Airflow DAG no_drift
    af_headers = _airflow_auth_headers(project)
    # Wait briefly for scheduler to parse DAG
    _wait_http_200(f"{airflow_url}/api/v1/dags/bank_marketing_retraining", headers=af_headers)
    run_id_nodrift = f"smoke_nodrift_{int(time.time())}"
    _trigger_dag(airflow_url, af_headers, dag_run_id=run_id_nodrift, scenario="no_drift")
    res_nodrift = _wait_dag_run(airflow_url, af_headers, run_id_nodrift)
    if res_nodrift.get("state") != "success":
        raise SmokeFailure(f"no_drift DAG run failed: {res_nodrift}")
    scenarios["scenarios"]["3_airflow_no_drift"] = {
        "passed": True,
        "dag_run_id": run_id_nodrift,
        "state": res_nodrift.get("state"),
    }

    # Scenario 4: Airflow DAG contact_drift -> Staging v2 + second run -> awaiting_ab
    run_id_drift = f"smoke_drift_{int(time.time())}"
    _trigger_dag(airflow_url, af_headers, dag_run_id=run_id_drift, scenario="contact_drift")
    res_drift = _wait_dag_run(airflow_url, af_headers, run_id_drift, timeout_s=600.0)
    if res_drift.get("state") != "success":
        raise SmokeFailure(f"contact_drift DAG run failed: {res_drift}")

    reg_list = json.loads(
        _exec(
            project,
            "airflow-scheduler",
            "/opt/venv/ml/bin/python",
            "-m",
            "src.manage_registry",
            "--project-root",
            "/app",
            "--tracking-uri",
            "http://mlflow:5000",
            "list",
        ).splitlines()[-1]
    )
    aliases = reg_list.get("aliases", {})
    if aliases.get("champion") != "1" or aliases.get("challenger") != "2":
        raise SmokeFailure(f"Unexpected registry aliases after contact_drift DAG: {reg_list}")

    run_id_awaiting = f"smoke_awaiting_{int(time.time())}"
    _trigger_dag(airflow_url, af_headers, dag_run_id=run_id_awaiting, scenario="contact_drift")
    res_awaiting = _wait_dag_run(airflow_url, af_headers, run_id_awaiting)
    if res_awaiting.get("state") != "success":
        raise SmokeFailure(f"awaiting_ab DAG run failed: {res_awaiting}")

    scenarios["scenarios"]["4_airflow_contact_drift"] = {
        "passed": True,
        "drift_run_id": run_id_drift,
        "awaiting_ab_run_id": run_id_awaiting,
        "aliases_after": aliases,
    }

    # Scenario 5: Flask A/B Router 50/50 & 70/30, idempotency, 409/422 errors
    exp50 = "smoke-demo-50-50"
    _exec(
        project,
        "flask-router",
        "/opt/venv/ml/bin/python",
        "-m",
        "src.manage_ab",
        "--root",
        "/app",
        "--tracking-uri",
        "http://mlflow:5000",
        "create-demo",
        "--experiment-id",
        exp50,
        "--weight-a",
        "50",
        "--weight-b",
        "50",
    )
    _exec(
        project,
        "flask-router",
        "/opt/venv/ml/bin/python",
        "-m",
        "src.manage_ab",
        "--root",
        "/app",
        "--tracking-uri",
        "http://mlflow:5000",
        "activate",
        "--experiment-id",
        exp50,
    )
    exp70 = "smoke-demo-70-30"
    _exec(
        project,
        "flask-router",
        "/opt/venv/ml/bin/python",
        "-m",
        "src.manage_ab",
        "--root",
        "/app",
        "--tracking-uri",
        "http://mlflow:5000",
        "create-demo",
        "--experiment-id",
        exp70,
        "--weight-a",
        "70",
        "--weight-b",
        "30",
    )
    _exec(
        project,
        "flask-router",
        "/opt/venv/ml/bin/python",
        "-m",
        "src.manage_ab",
        "--root",
        "/app",
        "--tracking-uri",
        "http://mlflow:5000",
        "activate",
        "--experiment-id",
        exp70,
    )
    ready_status, ready_body = _http_json(f"{flask_url}/ready")
    if ready_status != 200:
        raise SmokeFailure(f"Flask /ready failed: {ready_status} {ready_body}")

    # Test 50/50 split & idempotency
    p_req = {
        "experiment_id": exp50,
        "request_id": "smoke-req-001",
        "assignment_unit_id": "client-alpha",
        "features": _sample_payload(),
    }
    st1, r1 = _http_json(f"{flask_url}/predict", method="POST", payload=p_req)
    st2, r2 = _http_json(f"{flask_url}/predict", method="POST", payload=p_req)
    if st1 != 200 or st2 != 200 or r1 != r2:
        raise SmokeFailure(f"Idempotency check failed: {st1} {r1} vs {st2} {r2}")

    conflict_req = {**p_req, "assignment_unit_id": "client-changed"}
    st_409, r_409 = _http_json(f"{flask_url}/predict", method="POST", payload=conflict_req)
    if st_409 != 409:
        raise SmokeFailure(f"Expected 409 on payload conflict, got {st_409} {r_409}")

    bad_req = {
        "experiment_id": exp50,
        "request_id": "bad-001",
        "assignment_unit_id": "bad-client",
        "features": {"age": "NaN_text"},
    }
    st_422, _ = _http_json(f"{flask_url}/predict", method="POST", payload=bad_req)
    if st_422 != 422:
        raise SmokeFailure(f"Expected 422 on invalid features, got {st_422}")

    for i in range(25):
        _http_json(
            f"{flask_url}/predict",
            method="POST",
            payload={
                "experiment_id": exp70,
                "request_id": f"smoke70-{i}",
                "assignment_unit_id": f"user-{i}",
                "features": _sample_payload(),
            },
        )
    st_stats, stats70 = _http_json(f"{flask_url}/experiments/{exp70}/stats")
    if (
        st_stats != 200
        or stats70.get("total_requests", 0) != 25
        or stats70.get("successful_predictions", 0) != 25
    ):
        raise SmokeFailure(f"Unexpected 70/30 stats: {st_stats} {stats70}")

    scenarios["scenarios"]["5_flask_ab_router"] = {
        "passed": True,
        "ready": ready_body,
        "idempotency_group": r1.get("group"),
        "conflict_status": st_409,
        "validation_error_status": st_422,
        "stats_70_30": stats70,
    }

    # Scenario 6: Synthetic statistical evaluation + fail-closed release verifier
    rel_check = json.loads(
        _exec(
            project,
            "flask-router",
            "/opt/venv/ml/bin/python",
            "-m",
            "tools.smoke_release_check",
        ).splitlines()[-1]
    )
    if (
        not rel_check.get("tamper_rejected")
        or rel_check.get("promoted_champion") != "2"
        or rel_check.get("rolled_back_champion") != "1"
    ):
        raise SmokeFailure(f"Release verifier / promote / rollback failed: {rel_check}")
    _write_json(reports_dir / "release_verifier_checks.json", rel_check)
    scenarios["scenarios"]["6_release_verifier_promote_rollback"] = {
        "passed": True,
        **rel_check,
    }

    # Scenario 7: Container restart persistence
    _compose(project, "down")
    _compose(project, "up", "-d", "--wait")
    _wait_http_200(f"{mlflow_url}/health")
    _wait_http_200(f"{flask_url}/health")
    _wait_http_200(f"{airflow_url}/health")
    st_replay, r_replay = _http_json(f"{flask_url}/predict", method="POST", payload=p_req)
    if st_replay != 200 or r_replay != r1:
        raise SmokeFailure(f"Persistence after restart failed: {st_replay} {r_replay}")
    scenarios["scenarios"]["7_restart_persistence"] = {
        "passed": True,
        "idempotent_replay_after_restart": True,
    }

    # Scenario 8: Fault injection (transient MLflow stop -> Airflow retry recovery)
    _compose(project, "stop", "mlflow")
    run_id_fault = f"smoke_fault_{int(time.time())}"
    af_headers = _airflow_auth_headers(project)
    _trigger_dag(airflow_url, af_headers, dag_run_id=run_id_fault, scenario="no_drift")
    # Wait until preflight finishes attempt 1 (up_for_retry) before restarting mlflow
    ti_url = (
        f"{airflow_url}/api/v1/dags/bank_marketing_retraining"
        f"/dagRuns/{run_id_fault}/taskInstances/preflight_checks"
    )
    observed_retry = False
    for _ in range(45):
        st_ti, ti_data = _http_json(ti_url, headers=af_headers)
        if st_ti == 200 and ti_data.get("state") in {"up_for_retry", "deferred"}:
            observed_retry = True
            break
        time.sleep(1.5)
    _compose(project, "start", "mlflow")
    _wait_http_200(f"{mlflow_url}/health")
    res_fault = _wait_dag_run(airflow_url, af_headers, run_id_fault)
    if res_fault.get("state") != "success":
        raise SmokeFailure(f"DAG did not recover after transient MLflow outage: {res_fault}")
    scenarios["scenarios"]["8_fault_injection_and_recovery"] = {
        "passed": True,
        "dag_run_id": run_id_fault,
        "observed_retry_state": observed_retry,
        "final_state": res_fault.get("state"),
    }

    stats_rows = _collect_docker_stats(project)
    _write_json(reports_dir / "resource_usage.json", {"containers": stats_rows})
    scenarios["completed_at_utc"] = datetime.now(UTC).isoformat()
    scenarios["all_passed"] = True
    _write_json(reports_dir / "smoke_scenarios.json", scenarios)
    print(json.dumps({"status": "completed", "all_passed": True, "reports_dir": str(reports_dir)}))

    if not args.keep_up:
        _compose(project, "down", "-v")


if __name__ == "__main__":
    main()
