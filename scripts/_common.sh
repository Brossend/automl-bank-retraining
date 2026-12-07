#!/usr/bin/env bash

resolve_python_env() {
    local role="$1"
    local root="$2"
    local candidate=""

    if [[ "$role" == "ml" ]]; then
        for var_name in ML_PYTHON MLFLOW_PYTHON; do
            if [[ -n "${!var_name:-}" ]]; then
                candidate="${!var_name}"
                if [[ -x "$candidate" ]]; then
                    printf '%s\n' "$candidate"
                    return 0
                fi
                echo "Configured $var_name is not executable: $candidate" >&2
                return 1
            fi
        done
        for candidate in \
            "$root/.venv-ml/bin/python" \
            "$root/.venv/bin/python" \
            "/opt/venv/ml/bin/python" \
            "${HOME}/.automl-bank-stage1/ml/bin/python"; do
            if [[ -x "$candidate" ]]; then
                printf '%s\n' "$candidate"
                return 0
            fi
        done
        echo "ML Python interpreter not found. Set ML_PYTHON or create .venv-ml." >&2
        return 1
    fi

    if [[ "$role" == "airflow" ]]; then
        if [[ -n "${AIRFLOW_PYTHON:-}" ]]; then
            candidate="$AIRFLOW_PYTHON"
            if [[ -x "$candidate" ]]; then
                printf '%s\n' "$candidate"
                return 0
            fi
            echo "Configured AIRFLOW_PYTHON is not executable: $candidate" >&2
            return 1
        fi
        for candidate in \
            "$root/.venv-airflow/bin/python" \
            "/opt/venv/airflow/bin/python" \
            "${HOME}/.automl-bank-stage1/airflow/bin/python"; do
            if [[ -x "$candidate" ]]; then
                printf '%s\n' "$candidate"
                return 0
            fi
        done
        echo "Airflow Python interpreter not found. Set AIRFLOW_PYTHON or create .venv-airflow." >&2
        return 1
    fi

    echo "Unknown python role: $role" >&2
    return 2
}

health_host_for() {
    local bind_host="$1"
    if [[ "$bind_host" == "0.0.0.0" || "$bind_host" == "::" ]]; then
        printf '127.0.0.1\n'
    else
        printf '%s\n' "$bind_host"
    fi
}
