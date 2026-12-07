#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=scripts/_common.sh
source "$root/scripts/_common.sh"

export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-automl-bank-stage10-smoke}"
export MLFLOW_PORT="${MLFLOW_PORT:-15000}"
export FLASK_PORT="${FLASK_PORT:-18000}"
export AIRFLOW_PORT="${AIRFLOW_PORT:-18080}"
export PROJECT_IMAGE="${PROJECT_IMAGE:-automl-bank-retraining:stage10}"

py=$(resolve_python_env ml "$root" 2>/dev/null || command -v python3)

cd "$root"
exec "$py" -m tools.docker_smoke \
    --project "$COMPOSE_PROJECT_NAME" \
    --mlflow-port "$MLFLOW_PORT" \
    --flask-port "$FLASK_PORT" \
    --airflow-port "$AIRFLOW_PORT" \
    --image "$PROJECT_IMAGE" \
    "$@"
