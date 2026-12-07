#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=scripts/_common.sh
source "$root/scripts/_common.sh"

directory="${MLFLOW_DIR:-$root/.runtime/mlflow}"
pid_file="$directory/server.pid"
host="${MLFLOW_HOST:-127.0.0.1}"
port="${MLFLOW_PORT:-5000}"
health_host=$(health_host_for "$host")
tracking="${MLFLOW_TRACKING_URI:-http://$health_host:$port}"
backend_store="${MLFLOW_BACKEND_STORE_URI:-sqlite:///tracking.db}"
artifacts_dest="${MLFLOW_ARTIFACTS_DIR:-./artifacts}"
python=$(resolve_python_env ml "$root")

server_pid() {
    local pid
    [[ -f "$pid_file" ]] || return 1
    read -r pid < "$pid_file"
    [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/cmdline" ]] || return 1
    grep -qF -- 'sqlite:///tracking.db' < <(tr '\0' '\n' < "/proc/$pid/cmdline") || return 1
    [[ "$(readlink "/proc/$pid/cwd")" == "$directory" ]] || return 1
    printf '%s\n' "$pid"
}

case "${1:-}" in
    start)
        if pid=$(server_pid); then
            if ! curl --silent --fail "$tracking/health" > /dev/null; then
                echo "Existing MLflow process is unhealthy. See $directory/server.log" >&2
                exit 1
            fi
            echo "MLflow already running at $tracking (PID $pid)"
            exit 0
        fi
        if [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
            echo "Port $port is in use." >&2
            exit 1
        fi
        if [[ "$artifacts_dest" == ./* ]]; then
            mkdir -p "$directory/${artifacts_dest#./}"
        else
            mkdir -p "$artifacts_dest"
        fi
        cd "$directory"
        export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        nohup setsid "$python" -m mlflow server --host "$host" --port "$port" --workers 1 \
            --backend-store-uri "$backend_store" --serve-artifacts \
            --artifacts-destination "$artifacts_dest" >> server.log 2>&1 < /dev/null &
        pid=$!
        printf '%s\n' "$pid" > "$pid_file"
        for (( attempt=0; attempt<60; attempt++ )); do
            if curl --silent --fail "$tracking/health" > /dev/null && server_pid > /dev/null; then
                echo "MLflow ready at $tracking (PID $pid)"
                exit 0
            fi
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.5
        done
        echo "MLflow did not become ready. See $directory/server.log" >&2
        exit 1
        ;;
    stop)
        if pid=$(server_pid); then
            kill -TERM -- "-$pid"
            for (( attempt=0; attempt<20; attempt++ )); do
                server_pid > /dev/null || break
                sleep 0.5
            done
            if server_pid > /dev/null; then
                echo "MLflow is still stopping (PID $pid)" >&2
                exit 1
            fi
        fi
        rm -f "$pid_file"
        ;;
    status)
        if pid=$(server_pid) && curl --silent --fail "$tracking/health" > /dev/null; then
            echo "MLflow running at $tracking (PID $pid)"
        else
            echo "MLflow is unavailable at $tracking" >&2
            exit 1
        fi
        ;;
    *)
        echo "Usage: bash scripts/mlflow.sh {start|stop|status}" >&2
        exit 2
        ;;
esac
