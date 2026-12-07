#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=scripts/_common.sh
source "$root/scripts/_common.sh"

compose_mode=false
offline_flag=""
cache_dir=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --compose)
            compose_mode=true
            shift
            ;;
        --offline)
            offline_flag="--offline"
            shift
            ;;
        --cache-dir)
            cache_dir="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$compose_mode" == true ]]; then
    extra_args=()
    [[ -n "$offline_flag" ]] && extra_args+=("$offline_flag")
    [[ -n "$cache_dir" ]] && extra_args+=(--cache-dir "$cache_dir")
    exec docker compose exec -T airflow-scheduler bash /app/scripts/bootstrap.sh "${extra_args[@]}"
fi

py=$(resolve_python_env ml "$root")
tracking_uri="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"

for (( i=0; i<30; i++ )); do
    if curl --silent --fail "$tracking_uri/health" > /dev/null; then
        break
    fi
    if (( i == 29 )); then
        echo "MLflow is not reachable at $tracking_uri" >&2
        exit 1
    fi
    sleep 1
done

cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export MLFLOW_TRACKING_URI="$tracking_uri"
export MLFLOW_REGISTRY_URI="$tracking_uri"

prepared_step="reused"
if [[ ! -f "$root/data/processed/bank-marketing/split_manifest.json" \
    || ! -f "$root/data/holdout/bank-marketing/ab_test_features.csv" ]]; then
    prep_cmd=("$py" -m src.prepare_data --root "$root")
    [[ -n "$offline_flag" ]] && prep_cmd+=("$offline_flag")
    [[ -n "$cache_dir" ]] && prep_cmd+=(--cache-dir "$cache_dir")
    "${prep_cmd[@]}"
    prepared_step="created"
fi

drift_step="reused"
if [[ ! -f "$root/data/drift/reference_profile.json" \
    || ! -f "$root/data/drift/no_drift/current_features.csv" \
    || ! -f "$root/data/drift/contact_drift/current_features.csv" ]]; then
    "$py" -m src.monitor_drift --root "$root" --tracking-uri "$tracking_uri" run
    drift_step="created"
fi

baseline_step="reused"
find_prod_version() {
    "$py" - "$tracking_uri" <<'PY'
import sys
from mlflow import MlflowClient
import mlflow

uri = sys.argv[1]
mlflow.set_tracking_uri(uri)
mlflow.set_registry_uri(uri)
client = MlflowClient(tracking_uri=uri, registry_uri=uri)
try:
    versions = client.search_model_versions("name='bank-marketing-response'")
except Exception:
    versions = []
prod = [v for v in versions if v.current_stage == "Production" and v.status == "READY"]
print(prod[0].version if prod else "")
PY
}

prod_ver=$(find_prod_version)
if [[ -z "$prod_ver" ]]; then
    "$py" -m src.train_baseline --root "$root" --tracking-uri "$tracking_uri"
    baseline_step="created"
    prod_ver=$(find_prod_version)
fi

verify_out=$("$py" -m src.manage_registry --project-root "$root" --tracking-uri "$tracking_uri" verify --version "$prod_ver")
printf '{"status":"completed","tracking_uri":%s,"data_preparation":"%s","drift_baseline":"%s","baseline_model":"%s","registry":%s}\n' \
    "$("$py" -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$tracking_uri")" \
    "$prepared_step" \
    "$drift_step" \
    "$baseline_step" \
    "$(printf '%s\n' "$verify_out" | tail -n 1)"
