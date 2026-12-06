#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
runtime_dir="$root/.runtime/ab"
pid_file="$runtime_dir/flask.pid"
log_file="$runtime_dir/flask.log"
host="${AB_HOST:-127.0.0.1}"
port="${AB_PORT:-8000}"
tracking_uri="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
db_path="${AB_DB_PATH:-$runtime_dir/experiments.sqlite3}"

if [[ -n "${ML_PYTHON:-}" ]]; then
    py="$ML_PYTHON"
elif [[ -x "$root/.venv-ml/bin/python" ]]; then
    py="$root/.venv-ml/bin/python"
else
    py="/home/bross/.automl-bank-stage1/ml/bin/python"
fi

server_pid() {
    local pid
    [[ -f "$pid_file" ]] || return 1
    read -r pid < "$pid_file"
    [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/cmdline" ]] || return 1
    grep -qF -- "src.ab_api" < <(tr '\0' '\n' < "/proc/$pid/cmdline") || return 1
    [[ "$(readlink "/proc/$pid/cwd")" == "$root" ]] || return 1
    printf '%s\n' "$pid"
}

case "${1:-}" in
    start)
        mkdir -p "$runtime_dir"
        if pid=$(server_pid); then
            if curl --silent --fail "http://$host:$port/health" > /dev/null; then
                echo "Flask A/B Router already running at http://$host:$port (PID $pid)"
                exit 0
            fi
            echo "Existing Flask A/B Router PID $pid is unhealthy. See $log_file" >&2
            exit 1
        fi
        if [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
            echo "Port $port is already in use." >&2
            exit 1
        fi
        cd "$root"
        export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
        export MLFLOW_TRACKING_URI="$tracking_uri"
        export MLFLOW_REGISTRY_URI="$tracking_uri"
        export AB_HOST="$host"
        export AB_PORT="$port"
        export AB_DB_PATH="$db_path"
        cmd=("$py" -m src.ab_api --root "$root" --host "$host" --port "$port" --db-path "$db_path" --tracking-uri "$tracking_uri")
        if [[ -n "${AB_CONFIG_PATH:-}" ]]; then
            cmd+=(--config "$AB_CONFIG_PATH")
        fi
        nohup setsid "${cmd[@]}" >> "$log_file" 2>&1 < /dev/null &
        pid=$!
        printf '%s\n' "$pid" > "$pid_file"
        for (( attempt=0; attempt<60; attempt++ )); do
            if curl --silent --fail "http://$host:$port/health" > /dev/null && server_pid > /dev/null; then
                echo "Flask A/B Router ready at http://$host:$port (PID $pid)"
                exit 0
            fi
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.5
        done
        echo "Flask A/B Router did not become ready. See $log_file" >&2
        exit 1
        ;;
    stop)
        if pid=$(server_pid); then
            kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
            for (( attempt=0; attempt<20; attempt++ )); do
                if ! kill -0 "$pid" 2>/dev/null && [[ -z "$(ss -H -ltn "sport = :$port")" ]]; then
                    break
                fi
                sleep 0.25
            done
            if kill -0 "$pid" 2>/dev/null || [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
                echo "Flask A/B Router is still stopping (PID $pid)" >&2
                exit 1
            fi
        fi
        rm -f "$pid_file"
        echo "Flask A/B Router stopped cleanly"
        ;;
    status)
        if pid=$(server_pid) && curl --silent --fail "http://$host:$port/health" > /dev/null; then
            echo "Flask A/B Router running at http://$host:$port (PID $pid)"
        else
            echo "Flask A/B Router is unavailable at http://$host:$port" >&2
            exit 1
        fi
        ;;
    *)
        echo "Usage: bash scripts/flask.sh {start|stop|status}" >&2
        exit 2
        ;;
esac
