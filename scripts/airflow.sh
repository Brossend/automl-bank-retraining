#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
airflow_home="$root/.runtime/airflow"
env_file="$airflow_home/airflow.env"
password_file="$airflow_home/admin_password"
web_pid_file="$airflow_home/webserver.pid"
sched_pid_file="$airflow_home/scheduler.pid"
web_url="http://127.0.0.1:8080"

if [[ -n "${AIRFLOW_PYTHON:-}" ]]; then
    py="$AIRFLOW_PYTHON"
elif [[ -x "$root/.venv-airflow/bin/python" ]]; then
    py="$root/.venv-airflow/bin/python"
else
    py="/home/bross/.automl-bank-stage1/airflow/bin/python"
fi

if [[ -n "${ML_PYTHON:-}" ]]; then
    ml_py="$ML_PYTHON"
elif [[ -x "$root/.venv-ml/bin/python" ]]; then
    ml_py="$root/.venv-ml/bin/python"
else
    ml_py="/home/bross/.automl-bank-stage1/ml/bin/python"
fi

airflow_bin="$(dirname "$py")/airflow"

ensure_secrets() {
    mkdir -p "$airflow_home/logs"
    if [[ ! -f "$env_file" ]]; then
        local fernet secret
        fernet=$("$py" -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())")
        secret=$("$py" -c "import secrets; print(secrets.token_urlsafe(32))")
        umask 077
        cat > "$env_file" <<EOF
AIRFLOW__CORE__FERNET_KEY=$fernet
AIRFLOW__WEBSERVER__SECRET_KEY=$secret
EOF
        chmod 600 "$env_file"
    fi
    if [[ ! -f "$password_file" ]]; then
        local pw
        pw=$("$py" -c "import secrets; print(secrets.token_urlsafe(18))")
        umask 077
        printf '%s\n' "$pw" > "$password_file"
        chmod 600 "$password_file"
    fi
}

export_env() {
    export PATH="$(dirname "$py"):$PATH"
    export AIRFLOW_HOME="$airflow_home"
    export AIRFLOW_BANK_ROOT="$root"
    export ML_PYTHON="$ml_py"
    export AIRFLOW__CORE__EXECUTOR="SequentialExecutor"
    export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="sqlite:///$airflow_home/airflow.db"
    export AIRFLOW__CORE__LOAD_EXAMPLES="false"
    export AIRFLOW__CORE__DAGS_FOLDER="$root/dags"
    export AIRFLOW__CORE__PARALLELISM="1"
    export AIRFLOW__CORE__MAX_ACTIVE_TASKS_PER_DAG="1"
    export AIRFLOW__CORE__MAX_ACTIVE_RUNS_PER_DAG="1"
    export AIRFLOW__CORE__DEFAULT_TIMEZONE="UTC"
    export AIRFLOW__WEBSERVER__WORKERS="1"
    export AIRFLOW__WEBSERVER__WEB_SERVER_HOST="127.0.0.1"
    export AIRFLOW__WEBSERVER__WEB_SERVER_PORT="8080"
    export AIRFLOW__WEBSERVER__BASE_URL="$web_url"
    export AIRFLOW__SCHEDULER__ENABLE_HEALTH_CHECK="true"
    export OPENBLAS_NUM_THREADS="1"
    export OMP_NUM_THREADS="1"
    export MKL_NUM_THREADS="1"
    export MPLBACKEND="Agg"
    if [[ -f "$env_file" ]]; then
        set -a
        # shellcheck disable=SC1090
        source "$env_file"
        set +a
    fi
}

pid_alive() {
    local pid_file="$1" marker="$2" pid
    [[ -f "$pid_file" ]] || return 1
    read -r pid < "$pid_file"
    [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/cmdline" ]] || return 1
    grep -qF -- "$marker" < <(tr '\0' '\n' < "/proc/$pid/cmdline") || return 1
    [[ "$(readlink "/proc/$pid/cwd")" == "$airflow_home" ]] || return 1
    printf '%s\n' "$pid"
}

case "${1:-}" in
    init)
        ensure_secrets
        export_env
        cd "$airflow_home"
        "$airflow_bin" db migrate
        "$airflow_bin" db check
        if ! "$airflow_bin" users list | grep -qE '^1\s+\|\s+admin\s+\|'; then
            pw=$(cat "$password_file")
            "$airflow_bin" users create \
                --username admin \
                --firstname MLOps \
                --lastname Admin \
                --role Admin \
                --email admin@local.invalid \
                --password "$pw"
        fi
        "$airflow_bin" dags reserialize
        echo "Airflow initialized at $airflow_home"
        ;;
    start)
        ensure_secrets
        export_env
        if [[ ! -f "$airflow_home/airflow.db" ]]; then
            echo "Airflow DB not initialized. Run: bash scripts/airflow.sh init" >&2
            exit 1
        fi
        cd "$airflow_home"

        if ! pid_alive "$web_pid_file" "webserver" > /dev/null; then
            if [[ -n "$(ss -H -ltn 'sport = :8080')" ]]; then
                echo "Port 8080 is already in use by another process." >&2
                exit 1
            fi
            nohup setsid "$airflow_bin" webserver --hostname 127.0.0.1 --port 8080 --workers 1 \
                >> "$airflow_home/logs/webserver.stdout.log" 2>&1 < /dev/null &
            printf '%s\n' "$!" > "$web_pid_file"
        fi

        if ! pid_alive "$sched_pid_file" "scheduler" > /dev/null; then
            nohup setsid "$airflow_bin" scheduler \
                >> "$airflow_home/logs/scheduler.stdout.log" 2>&1 < /dev/null &
            printf '%s\n' "$!" > "$sched_pid_file"
        fi

        for (( attempt=0; attempt<60; attempt++ )); do
            if curl --silent --fail "$web_url/health" > /dev/null \
                && pid_alive "$web_pid_file" "webserver" > /dev/null \
                && pid_alive "$sched_pid_file" "scheduler" > /dev/null; then
                echo "Airflow ready at $web_url (web PID $(cat "$web_pid_file"), sched PID $(cat "$sched_pid_file"))"
                exit 0
            fi
            sleep 0.5
        done
        echo "Airflow did not become ready. Check $airflow_home/logs/" >&2
        exit 1
        ;;
    stop)
        export_env
        for pair in "$sched_pid_file:scheduler" "$web_pid_file:webserver"; do
            pf="${pair%%:*}"
            mk="${pair##*:}"
            if pid=$(pid_alive "$pf" "$mk"); then
                kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
                for (( attempt=0; attempt<30; attempt++ )); do
                    pid_alive "$pf" "$mk" > /dev/null || break
                    sleep 0.5
                done
            fi
            rm -f "$pf"
        done
        echo "Airflow stopped cleanly"
        ;;
    status)
        export_env
        w_pid=$(pid_alive "$web_pid_file" "webserver" || true)
        s_pid=$(pid_alive "$sched_pid_file" "scheduler" || true)
        if [[ -n "$w_pid" && -n "$s_pid" ]] && curl --silent --fail "$web_url/health" > /dev/null; then
            echo "Airflow running at $web_url (webserver PID $w_pid, scheduler PID $s_pid)"
        else
            echo "Airflow is not healthy (webserver PID: ${w_pid:-none}, scheduler PID: ${s_pid:-none})" >&2
            exit 1
        fi
        ;;
    *)
        echo "Usage: bash scripts/airflow.sh {init|start|stop|status}" >&2
        exit 2
        ;;
esac
