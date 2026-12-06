"""Выполнение демонстрационных сценариев A/B Router, проверка задержек и построение графиков."""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np

from src.ab_assignment import assign_group
from src.ab_config import ExperimentConfig
from src.ab_store import ABStore
from src.download_data import write_atomic
from src.prepare_data import json_bytes

HASH_SAMPLES = 10_000
HTTP_REQUESTS_PER_MODE = 400


def http_json(
    url: str, method: str = "GET", payload: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=15) as resp:
            return int(resp.status), dict(json.loads(resp.read().decode("utf-8")))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = dict(json.loads(body))
        except json.JSONDecodeError:
            parsed = {"raw": body}
        return int(exc.code), parsed


def http_raw(url: str, data: bytes, content_type: str) -> tuple[int, dict[str, Any]]:
    req = Request(url, data=data, headers={"Content-Type": content_type}, method="POST")
    try:
        with urlopen(req, timeout=15) as resp:
            return int(resp.status), dict(json.loads(resp.read().decode("utf-8")))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = dict(json.loads(body))
        except json.JSONDecodeError:
            parsed = {"raw": body}
        return int(exc.code), parsed


def hash_distribution(config: ExperimentConfig, total: int = HASH_SAMPLES) -> dict[str, Any]:
    counts = {"A": 0, "B": 0}
    for index in range(total):
        unit = f"hash-user-{index:05d}"
        group = assign_group(config, unit).group
        counts[group] += 1
    return {
        "total_units": total,
        "groups": counts,
        "shares": {"A": counts["A"] / total, "B": counts["B"] / total},
    }


def _synthetic_variants(base: dict[str, object]) -> list[dict[str, object]]:
    jobs = ("management", "technician", "admin.", "blue-collar", "services")
    contacts = ("cellular", "telephone", "unknown")
    months = ("may", "jun", "jul", "aug", "nov")
    variants: list[dict[str, object]] = []
    for i in range(20):
        item = dict(base)
        item["age"] = 25 + (i * 3) % 45
        item["balance"] = -150 + i * 275
        item["job"] = jobs[i % len(jobs)]
        item["contact"] = contacts[i % len(contacts)]
        item["month"] = months[i % len(months)]
        item["campaign"] = 1 + (i % 4)
        variants.append(item)
    return variants


def send_http_series(
    base_url: str,
    experiment_id: str,
    variants: list[dict[str, object]],
    count: int,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    groups = {"A": 0, "B": 0}
    versions: dict[str, int] = {}
    samples: dict[str, dict[str, Any]] = {}

    for index in range(count):
        features = variants[index % len(variants)]
        payload = {
            "experiment_id": experiment_id,
            "request_id": f"{experiment_id}-req-{index:04d}",
            "assignment_unit_id": f"demo-user-{index:04d}",
            "features": features,
        }
        started = time.perf_counter()
        status, resp = http_json(f"{base_url}/predict", method="POST", payload=payload)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if status != 200:
            raise RuntimeError(f"Unexpected HTTP {status} during {experiment_id}: {resp}")
        latencies_ms.append(elapsed_ms)
        grp = str(resp["group"])
        ver = str(resp["model_version"])
        groups[grp] += 1
        versions[ver] = versions.get(ver, 0) + 1
        if grp not in samples:
            samples[grp] = {"request": payload, "response": resp}

    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "requests": count,
        "groups": groups,
        "shares": {"A": groups["A"] / count, "B": groups["B"] / count},
        "by_model_version": versions,
        "client_latency_ms": {
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(np.max(arr)),
            "mean_ms": float(np.mean(arr)),
        },
        "raw_latencies_ms": latencies_ms,
        "samples": samples,
    }


def _plot_distribution(
    out_path: Path,
    title: str,
    expected_a: int,
    expected_b: int,
    hash_shares: dict[str, float],
    http_shares: dict[str, float],
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    labels = ["Ожидание", f"Hash ({HASH_SAMPLES})", f"HTTP ({HTTP_REQUESTS_PER_MODE})"]
    a_vals = [expected_a, hash_shares["A"] * 100.0, http_shares["A"] * 100.0]
    b_vals = [expected_b, hash_shares["B"] * 100.0, http_shares["B"] * 100.0]
    x = np.arange(len(labels))
    ax.bar(x, a_vals, width=0.52, label="Группа A (v1 ExtraTrees)", color="#2b6cb0")
    ax.bar(x, b_vals, width=0.52, bottom=a_vals, label="Группа B (v2 LightGBM)", color="#ed8936")
    for idx, (a_v, b_v) in enumerate(zip(a_vals, b_vals, strict=True)):
        ax.text(
            idx, a_v / 2, f"{a_v:.1f}%", ha="center", va="center", color="white", fontweight="bold"
        )
        ax.text(
            idx,
            a_v + b_v / 2,
            f"{b_v:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Доля трафика, %")
    ax.set_ylim(0, 108)
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    write_atomic(out_path, buf.getvalue())


def _plot_versions(out_path: Path, stats_50: dict[str, Any], stats_70: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    modes = ["demo-50-50", "demo-70-30"]
    v1_counts = [stats_50["by_model_version"].get("1", 0), stats_70["by_model_version"].get("1", 0)]
    v2_counts = [stats_50["by_model_version"].get("2", 0), stats_70["by_model_version"].get("2", 0)]
    x = np.arange(len(modes))
    width = 0.34
    b1 = ax.bar(x - width / 2, v1_counts, width, label="Модель A (v1)", color="#2b6cb0")
    b2 = ax.bar(x + width / 2, v2_counts, width, label="Модель B (v2)", color="#ed8936")
    ax.bar_label(b1, padding=3)
    ax.bar_label(b2, padding=3)
    ax.set_xticks(x, modes)
    ax.set_ylabel("Количество успешных запросов")
    ax.set_title("Распределение HTTP-запросов по версиям моделей")
    ax.legend()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    write_atomic(out_path, buf.getvalue())


def _plot_latency(out_path: Path, lat_50: list[float], lat_70: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    ax.hist(
        lat_50,
        bins=25,
        alpha=0.6,
        label=f"50/50 (p50={np.percentile(lat_50, 50):.1f} мс)",
        color="#2b6cb0",
    )
    ax.hist(
        lat_70,
        bins=25,
        alpha=0.6,
        label=f"70/30 (p50={np.percentile(lat_70, 50):.1f} мс)",
        color="#38a169",
    )
    ax.set_xlabel("Время ответа HTTP /predict, мс")
    ax.set_ylabel("Количество запросов")
    ax.set_title("Распределение latency демонстрационных запросов")
    ax.legend()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    write_atomic(out_path, buf.getvalue())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--requests-per-mode", type=int, default=HTTP_REQUESTS_PER_MODE)
    args = parser.parse_args()

    root = args.root.resolve()
    base_url = args.base_url.rstrip("/")
    report_root = root / "reports/ab/demo"
    fig_root = root / "reports/figures/ab"
    db_path = root / ".runtime/ab/experiments.sqlite3"

    def run_cli(*cli_args: str) -> dict[str, Any]:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.manage_ab",
                "--root",
                str(root),
                "--tracking-uri",
                args.tracking_uri,
                *cli_args,
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        return dict(json.loads(proc.stdout.splitlines()[-1]))

    def registry_status() -> dict[str, Any]:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.manage_registry",
                "--project-root",
                str(root),
                "--tracking-uri",
                args.tracking_uri,
                "status",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        return dict(json.loads(proc.stdout.splitlines()[-1]))

    reg_before = registry_status()
    write_atomic(report_root / "registry_before.json", json_bytes(reg_before))

    # Stage 9 evaluation draft
    draft_res = run_cli(
        "evaluation-draft",
        "--output",
        str(report_root / "evaluation_protocol_draft.json"),
    )

    # Create & activate demo-50-50 and demo-70-30
    run_cli("create-demo", "--experiment-id", "demo-50-50", "--weight-a", "50", "--weight-b", "50")
    run_cli("activate", "--experiment-id", "demo-50-50")
    run_cli("create-demo", "--experiment-id", "demo-70-30", "--weight-a", "70", "--weight-b", "30")
    run_cli("activate", "--experiment-id", "demo-70-30")

    health_status, health_body = http_json(f"{base_url}/health")
    ready_status, ready_body = http_json(f"{base_url}/ready")
    if health_status != 200 or ready_status != 200:
        raise RuntimeError(
            f"Router not healthy/ready: health={health_status} ready={ready_status} {ready_body}"
        )

    base_example = json.loads((root / "config/baseline-example.json").read_bytes())
    variants = _synthetic_variants(base_example)

    store = ABStore(db_path)
    cfg_50 = store.get_experiment("demo-50-50").config
    cfg_70 = store.get_experiment("demo-70-30").config

    hash_50 = hash_distribution(cfg_50, HASH_SAMPLES)
    hash_70 = hash_distribution(cfg_70, HASH_SAMPLES)

    series_50 = send_http_series(base_url, "demo-50-50", variants, args.requests_per_mode)
    series_70 = send_http_series(base_url, "demo-70-30", variants, args.requests_per_mode)

    # Scenario 3: idempotency, conflict 409, and concurrent duplicate request_id
    sample_req = {
        "experiment_id": "demo-50-50",
        "request_id": "idemp-check-0001",
        "assignment_unit_id": "idemp-user-0001",
        "features": variants[0],
    }
    st_first, body_first = http_json(f"{base_url}/predict", method="POST", payload=sample_req)
    st_repeat, body_repeat = http_json(f"{base_url}/predict", method="POST", payload=sample_req)
    conflict_req = {**sample_req, "features": {**variants[0], "age": 55}}
    st_conflict, body_conflict = http_json(
        f"{base_url}/predict", method="POST", payload=conflict_req
    )
    conflict_unit_req = {**sample_req, "assignment_unit_id": "other-user-9999"}
    st_conflict_unit, body_conflict_unit = http_json(
        f"{base_url}/predict", method="POST", payload=conflict_unit_req
    )

    conc_req = {
        "experiment_id": "demo-50-50",
        "request_id": "conc-check-0001",
        "assignment_unit_id": "conc-user-0001",
        "features": variants[1],
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        conc_results = list(
            pool.map(
                lambda _: http_json(f"{base_url}/predict", method="POST", payload=conc_req),
                range(4),
            )
        )

    # Scenario 4: invalid requests
    invalid_cases = {
        "missing_feature": {
            "experiment_id": "demo-50-50",
            "request_id": "bad-001",
            "assignment_unit_id": "bad-u1",
            "features": {k: v for k, v in variants[0].items() if k != "age"},
        },
        "extra_duration": {
            "experiment_id": "demo-50-50",
            "request_id": "bad-002",
            "assignment_unit_id": "bad-u2",
            "features": {**variants[0], "duration": 120},
        },
        "invalid_category": {
            "experiment_id": "demo-50-50",
            "request_id": "bad-003",
            "assignment_unit_id": "bad-u3",
            "features": {**variants[0], "job": "astronaut"},
        },
        "wrong_type": {
            "experiment_id": "demo-50-50",
            "request_id": "bad-004",
            "assignment_unit_id": "bad-u4",
            "features": {**variants[0], "age": "40"},
        },
        "target_y_provided": {
            "experiment_id": "demo-50-50",
            "request_id": "bad-005",
            "assignment_unit_id": "bad-u5",
            "features": {**variants[0], "y": "yes"},
        },
        "unknown_experiment": {
            "experiment_id": "nonexistent-exp",
            "request_id": "bad-006",
            "assignment_unit_id": "bad-u6",
            "features": variants[0],
        },
    }
    error_results = {
        name: {"http_status": st, "body": body}
        for name, req_body in invalid_cases.items()
        for st, body in [http_json(f"{base_url}/predict", method="POST", payload=req_body)]
    }
    for name, raw_body, ctype in (
        ("malformed_json", b"{broken", "application/json"),
        ("invalid_content_type", b"plain text", "text/plain"),
        ("payload_too_large", b"x" * 70_000, "application/json"),
    ):
        st, body = http_raw(f"{base_url}/predict", raw_body, ctype)
        error_results[name] = {"http_status": st, "body": body}

    _, stats_50_before_restart = http_json(f"{base_url}/experiments/demo-50-50/stats")
    _, stats_70_before_restart = http_json(f"{base_url}/experiments/demo-70-30/stats")

    # Scenario 5: restart Flask and verify persistence & idempotency
    subprocess.run(["bash", "scripts/flask.sh", "stop"], cwd=root, check=True)
    subprocess.run(["bash", "scripts/flask.sh", "start"], cwd=root, check=True)
    st_after_restart, body_after_restart = http_json(
        f"{base_url}/predict", method="POST", payload=sample_req
    )
    _, stats_50_after_restart = http_json(f"{base_url}/experiments/demo-50-50/stats")
    _, stats_70_after_restart = http_json(f"{base_url}/experiments/demo-70-30/stats")

    # Export both experiments cleanly
    exp_50 = run_cli(
        "export", "--experiment-id", "demo-50-50", "--output-dir", str(report_root / "demo-50-50")
    )
    exp_70 = run_cli(
        "export", "--experiment-id", "demo-70-30", "--output-dir", str(report_root / "demo-70-30")
    )

    # Log aggregated demo summaries to MLflow experiment bank-marketing-ab-router-demo
    mlflow_50 = run_cli(
        "log-demo-mlflow",
        "--experiment-id",
        "demo-50-50",
        "--summary-path",
        str(report_root / "demo-50-50/traffic_summary.json"),
    )
    mlflow_70 = run_cli(
        "log-demo-mlflow",
        "--experiment-id",
        "demo-70-30",
        "--summary-path",
        str(report_root / "demo-70-30/traffic_summary.json"),
    )

    reg_after = registry_status()
    write_atomic(report_root / "registry_after.json", json_bytes(reg_after))
    if reg_before != reg_after:
        raise RuntimeError("Working MLflow Registry changed during A/B Router demo!")

    routing_checks = {
        "hash_distribution_10000": {"demo-50-50": hash_50, "demo-70-30": hash_70},
        "http_series": {
            "demo-50-50": {k: v for k, v in series_50.items() if k != "raw_latencies_ms"},
            "demo-70-30": {k: v for k, v in series_70.items() if k != "raw_latencies_ms"},
        },
        "mlflow_demo_runs": {"demo-50-50": mlflow_50, "demo-70-30": mlflow_70},
        "evaluation_draft_status": draft_res["draft"]["protocol_status"],
    }
    latency_summary = {
        "demo-50-50": {
            "client_http_ms": series_50["client_latency_ms"],
            "router_server_ms": stats_50_after_restart["latency_ms"],
        },
        "demo-70-30": {
            "client_http_ms": series_70["client_latency_ms"],
            "router_server_ms": stats_70_after_restart["latency_ms"],
        },
    }
    error_checks = {
        "idempotent_replay": {
            "first_status": st_first,
            "repeat_status": st_repeat,
            "responses_identical": body_first == body_repeat,
            "response": body_first,
        },
        "conflict_different_features": {"http_status": st_conflict, "body": body_conflict},
        "conflict_different_unit": {"http_status": st_conflict_unit, "body": body_conflict_unit},
        "concurrent_same_request_id": {
            "statuses": [st for st, _ in conc_results],
            "all_identical": len({json.dumps(b, sort_keys=True) for _, b in conc_results}) == 1,
        },
        "invalid_requests": error_results,
    }
    restart_checks = {
        "idempotent_after_restart_status": st_after_restart,
        "idempotent_after_restart_identical": body_after_restart == body_first,
        "demo-50-50_counts_preserved": stats_50_before_restart == stats_50_after_restart,
        "demo-70-30_counts_preserved": stats_70_before_restart == stats_70_after_restart,
        "exports": {"demo-50-50": exp_50["summary"], "demo-70-30": exp_70["summary"]},
    }

    write_atomic(report_root / "routing_checks.json", json_bytes(routing_checks))
    write_atomic(report_root / "latency_summary.json", json_bytes(latency_summary))
    write_atomic(report_root / "error_checks.json", json_bytes(error_checks))
    write_atomic(report_root / "restart_checks.json", json_bytes(restart_checks))

    _plot_distribution(
        fig_root / "distribution_50_50.png",
        "Демо-распределение трафика 50/50",
        50,
        50,
        hash_50["shares"],
        series_50["shares"],
    )
    _plot_distribution(
        fig_root / "distribution_70_30.png",
        "Демо-распределение трафика 70/30",
        70,
        30,
        hash_70["shares"],
        series_70["shares"],
    )
    _plot_versions(
        fig_root / "requests_by_version.png", stats_50_after_restart, stats_70_after_restart
    )
    _plot_latency(
        fig_root / "latency_distribution.png",
        series_50["raw_latencies_ms"],
        series_70["raw_latencies_ms"],
    )

    print(
        json.dumps(
            {
                "status": "completed",
                "demo_50_50": stats_50_after_restart,
                "demo_70_30": stats_70_after_restart,
                "latency": latency_summary,
            },
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
