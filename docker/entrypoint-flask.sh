#!/usr/bin/env bash
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg

mkdir -p /app/.runtime/ab

exec /opt/venv/ml/bin/python -m gunicorn \
    --workers "${AB_WORKERS:-1}" \
    --threads "${AB_THREADS:-4}" \
    --bind "${AB_HOST:-0.0.0.0}:${AB_PORT:-8000}" \
    --access-logfile - \
    --error-logfile - \
    "src.ab_api:create_app()"
