#!/usr/bin/env bash
set -euo pipefail

airflow_home="${AIRFLOW_HOME:-/opt/airflow}"
env_file="$airflow_home/airflow.env"
password_file="$airflow_home/admin_password"
airflow_bin="/opt/venv/airflow/bin/airflow"
py_bin="/opt/venv/airflow/bin/python"

mkdir -p "$airflow_home/logs"

ensure_runtime_secrets() {
    if [[ ! -f "$env_file" ]]; then
        local fernet secret
        fernet="${AIRFLOW__CORE__FERNET_KEY:-$("$py_bin" -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())')}"
        secret="${AIRFLOW__WEBSERVER__SECRET_KEY:-$("$py_bin" -c 'import secrets; print(secrets.token_urlsafe(32))')}"
        umask 077
        cat > "$env_file" <<EOF
AIRFLOW__CORE__FERNET_KEY=$fernet
AIRFLOW__WEBSERVER__SECRET_KEY=$secret
EOF
        chmod 600 "$env_file"
    fi
    if [[ ! -f "$password_file" ]]; then
        local pw
        pw="${AIRFLOW_ADMIN_PASSWORD:-$("$py_bin" -c 'import secrets; print(secrets.token_urlsafe(18))')}"
        umask 077
        printf '%s\n' "$pw" > "$password_file"
        chmod 600 "$password_file"
    fi
}

load_runtime_env() {
    export PATH="/opt/venv/airflow/bin:$PATH"
    export AIRFLOW_HOME="$airflow_home"
    export AIRFLOW_BANK_ROOT="${AIRFLOW_BANK_ROOT:-/app}"
    export ML_PYTHON="${ML_PYTHON:-/opt/venv/ml/bin/python}"
    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export MPLBACKEND=Agg
    if [[ -f "$env_file" ]]; then
        set -a
        # shellcheck disable=SC1090
        source "$env_file"
        set +a
    fi
}

cmd="${1:-}"
case "$cmd" in
    init)
        ensure_runtime_secrets
        load_runtime_env
        "$airflow_bin" db migrate
        "$airflow_bin" db check
        admin_user="${AIRFLOW_ADMIN_USER:-admin}"
        if ! "$airflow_bin" users list | grep -qE "^[0-9]+\s+\|\s+${admin_user}\s+\|"; then
            pw=$(cat "$password_file")
            "$airflow_bin" users create \
                --username "$admin_user" \
                --firstname MLOps \
                --lastname Admin \
                --role Admin \
                --email admin@local.invalid \
                --password "$pw"
        fi
        "$airflow_bin" dags reserialize
        ;;
    webserver)
        load_runtime_env
        exec "$airflow_bin" webserver \
            --hostname "${AIRFLOW_HOST:-0.0.0.0}" \
            --port "${AIRFLOW_PORT_INTERNAL:-8080}" \
            --workers "${AIRFLOW_WEBSERVER_WORKERS:-1}"
        ;;
    scheduler)
        load_runtime_env
        exec "$airflow_bin" scheduler
        ;;
    *)
        echo "Usage: entrypoint-airflow.sh {init|webserver|scheduler}" >&2
        exit 2
        ;;
esac
