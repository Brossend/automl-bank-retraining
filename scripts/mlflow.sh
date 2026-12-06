#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
directory="$root/.runtime/mlflow"
pid_file="$directory/server.pid"
tracking=http://127.0.0.1:5000
python=${MLFLOW_PYTHON:-"$root/.venv-ml/bin/python"}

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
        if [[ -n "$(ss -H -ltn 'sport = :5000')" ]]; then
            echo 'Port 5000 is in use.' >&2
            exit 1
        fi
        mkdir -p "$directory/artifacts"
        cd "$directory"
        export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        nohup setsid "$python" -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
            --backend-store-uri sqlite:///tracking.db --serve-artifacts \
            --artifacts-destination ./artifacts >> server.log 2>&1 < /dev/null &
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
