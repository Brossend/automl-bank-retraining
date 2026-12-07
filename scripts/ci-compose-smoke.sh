#!/usr/bin/env bash
set -euo pipefail

: "${COMPOSE_PROJECT_NAME:?Set an isolated Compose project name}"
: "${GIT_SHA:?Set the commit SHA under test}"
mkdir -p reports/ci

check_health() {
    docker compose exec -T mlflow curl -fsS http://127.0.0.1:5000/health
    docker compose exec -T flask-router curl -fsS http://127.0.0.1:8000/health
    docker compose exec -T airflow-webserver curl -fsS http://127.0.0.1:8080/health
    docker compose exec -T airflow-scheduler curl -fsS http://127.0.0.1:8974/health
}

airflow_variables() {
    docker compose exec -T airflow-webserver sh -ec '
        set -a
        . "$AIRFLOW_HOME/airflow.env"
        exec /opt/venv/airflow/bin/airflow variables "$@"
    ' sh "$@"
}

docker compose up -d --no-build --wait --wait-timeout 240
check_health

# The container tests use temporary MLflow/SQLite and synthetic A/B fixtures.
if docker compose exec -T flask-router /opt/venv/ml/bin/python -m pytest -q \
    tests/test_config_portability.py tests/test_ab_statistics.py tests/test_ab_release.py \
    tests/test_ab_api.py tests/test_ab_store.py \
    --junitxml=/tmp/ci-smoke-junit.xml; then
    test_status=0
else
    test_status=$?
fi
docker compose cp flask-router:/tmp/ci-smoke-junit.xml reports/ci/junit.xml
if (( test_status != 0 )); then
    exit "$test_status"
fi

run_id=$(docker compose exec -T -e MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
    mlflow /opt/venv/ml/bin/python - "$GIT_SHA" <<'PY'
import sys
from mlflow import MlflowClient

client = MlflowClient()
experiment_id = client.create_experiment("ci-restart-persistence")
run = client.create_run(experiment_id, tags={"ci.commit": sys.argv[1]})
client.log_text(run.info.run_id, sys.argv[1], "commit.txt")
client.set_terminated(run.info.run_id)
print(run.info.run_id)
PY
)
airflow_variables set ci_restart_commit "$GIT_SHA"
docker compose exec -T flask-router /opt/venv/ml/bin/python - "$GIT_SHA" <<'PY'
import sys
from pathlib import Path

from src.ab_store import ABStore

ABStore(Path(".runtime/ab/experiments.sqlite3")).log_failure(
    experiment_id=None,
    request_id=sys.argv[1],
    assignment_unit_id=None,
    error_code="ci-restart-marker",
    http_status=422,
    message="Synthetic persistence marker",
)
PY

docker compose down
docker compose up -d --no-build --wait --wait-timeout 240
check_health

docker compose exec -T -e MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
    mlflow /opt/venv/ml/bin/python - "$run_id" "$GIT_SHA" <<'PY'
import sys
from pathlib import Path
from mlflow import MlflowClient

run_id, commit = sys.argv[1:]
client = MlflowClient()
run = client.get_run(run_id)
assert run.info.status == "FINISHED"
assert run.data.tags["ci.commit"] == commit
assert Path(client.download_artifacts(run_id, "commit.txt")).read_text() == commit
print("MLflow SQLite and artifact persisted")
PY
test "$(airflow_variables get ci_restart_commit)" = "$GIT_SHA"
echo "Airflow variable persisted"
docker compose exec -T flask-router /opt/venv/ml/bin/python - "$GIT_SHA" <<'PY'
import sqlite3
import sys
from contextlib import closing

with closing(sqlite3.connect("file:.runtime/ab/experiments.sqlite3?mode=ro", uri=True)) as db:
    assert db.execute(
        "SELECT COUNT(*) FROM request_failures WHERE request_id = ? AND error_code = ?",
        (sys.argv[1], "ci-restart-marker"),
    ).fetchone() == (1,)
print("Flask SQLite marker persisted")
PY
