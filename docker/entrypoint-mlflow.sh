#!/usr/bin/env bash
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p /var/lib/mlflow/artifacts

exec /opt/venv/ml/bin/python -m mlflow server \
    --host "${MLFLOW_HOST:-0.0.0.0}" \
    --port "${MLFLOW_PORT_INTERNAL:-5000}" \
    --workers "${MLFLOW_WORKERS:-1}" \
    --backend-store-uri "${MLFLOW_BACKEND_STORE_URI:-sqlite:////var/lib/mlflow/tracking.db}" \
    --serve-artifacts \
    --artifacts-destination "${MLFLOW_ARTIFACTS_DESTINATION:-/var/lib/mlflow/artifacts}"
