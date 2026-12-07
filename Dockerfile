# syntax=docker/dockerfile:1.7

FROM python:3.11.18-slim-bookworm AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    sqlite3 \
    procps \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -g 1000 mlops \
    && useradd -u 1000 -g 1000 -m -s /bin/bash mlops

FROM base AS builder

RUN pip install --no-cache-dir uv==0.6.14

WORKDIR /build
COPY config/requirements-ml.lock.txt config/requirements-airflow.txt config/airflow-constraints-3.11.txt ./config/

RUN uv venv /opt/venv/ml --python python3 \
    && uv pip install --python /opt/venv/ml/bin/python --no-cache --require-hashes -r config/requirements-ml.lock.txt \
    && uv pip check --python /opt/venv/ml/bin/python

RUN uv venv /opt/venv/airflow --python python3 \
    && uv pip install --python /opt/venv/airflow/bin/python --no-cache -c config/airflow-constraints-3.11.txt -r config/requirements-airflow.txt \
    && uv pip check --python /opt/venv/airflow/bin/python

FROM base AS runtime

ARG GIT_SHA=nogit
ENV GIT_SHA=${GIT_SHA} \
    AIRFLOW_BANK_ROOT=/app \
    ML_PYTHON=/opt/venv/ml/bin/python \
    AIRFLOW_PYTHON=/opt/venv/airflow/bin/python

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=mlops:mlops config ./config
COPY --chown=mlops:mlops src ./src
COPY --chown=mlops:mlops orchestration ./orchestration
COPY --chown=mlops:mlops dags ./dags
COPY --chown=mlops:mlops scripts ./scripts
COPY --chown=mlops:mlops tools ./tools
COPY --chown=mlops:mlops tests ./tests
COPY --chown=mlops:mlops docker ./docker
COPY --chown=mlops:mlops pyproject.toml README.md main.py ./

RUN sed -i 's/\r$//' /app/scripts/*.sh /app/docker/*.sh \
    && chmod +x /app/scripts/*.sh /app/docker/*.sh \
    && mkdir -p \
        /app/data \
        /app/models \
        /app/reports \
        /app/.runtime/ab \
        /app/.runtime/mlflow \
        /app/.runtime/retraining \
        /var/lib/mlflow/artifacts \
        /opt/airflow/logs \
    && chown -R mlops:mlops /app /var/lib/mlflow /opt/airflow

USER mlops
