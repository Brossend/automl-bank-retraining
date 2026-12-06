"""Управление изолированным демонстрационным контуром (порт 5001) без доступа к holdout."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

from orchestration.config import load_airflow_config, resolve_ml_python
from orchestration.contracts import atomic_write_json

DEMO_PORT = 5001
DEMO_TRACKING_URI = f"http://127.0.0.1:{DEMO_PORT}"


def _demo_paths(workspace: Path) -> tuple[Path, Path, Path]:
    config = load_airflow_config(workspace)
    demo_repo = config.targets["demo"].project_root
    mlflow_dir = workspace / ".runtime/demo/mlflow"
    backup_dir = workspace / ".runtime/demo/backup"
    return demo_repo, mlflow_dir, backup_dir


def _copy_if_exists(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _init_git_repo(repo_dir: Path) -> None:
    if (repo_dir / ".git").exists():
        return
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Demo Runner"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "demo@local.invalid"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "chore: init isolated demo checkout"],
        cwd=repo_dir,
        check=True,
    )


def init_demo(workspace: Path) -> dict[str, Any]:
    demo_repo, mlflow_dir, backup_dir = _demo_paths(workspace)
    demo_repo.mkdir(parents=True, exist_ok=True)
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    backup_dir.mkdir(parents=True, exist_ok=True)

    # Copy code and configs cleanly; NEVER copy data/holdout or data/raw or .venv* or .runtime.
    for rel_dir in ("src", "config"):
        dst_dir = demo_repo / rel_dir
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(
            workspace / rel_dir, dst_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    for rel_file in ("pyproject.toml", "README.md"):
        if (workspace / rel_file).is_file():
            _copy_if_exists(workspace / rel_file, demo_repo / rel_file)

    processed_src = workspace / "data/processed/bank-marketing"
    processed_dst = demo_repo / "data/processed/bank-marketing"
    processed_dst.mkdir(parents=True, exist_ok=True)
    for item in processed_src.iterdir():
        if item.is_file():
            _copy_if_exists(item, processed_dst / item.name)

    drift_src = workspace / "data/drift"
    drift_dst = demo_repo / "data/drift"
    if drift_dst.exists():
        shutil.rmtree(drift_dst)
    shutil.copytree(drift_src, drift_dst)

    assert not (demo_repo / "data/holdout").exists()
    assert not (demo_repo / "data/raw").exists()
    _init_git_repo(demo_repo)

    # Backup clean current_features.csv for Scenario 4 fault injection / restore.
    _copy_if_exists(
        demo_repo / "data/drift/no_drift/current_features.csv",
        backup_dir / "no_drift_current_features.csv",
    )

    start_demo_mlflow(workspace)
    ml_python = resolve_ml_python(workspace)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
        "PYTHONPATH": str(demo_repo),
    }
    baseline_out = subprocess.run(
        [
            str(ml_python),
            "-m",
            "src.train_baseline",
            "--root",
            str(demo_repo),
            "--tracking-uri",
            DEMO_TRACKING_URI,
        ],
        cwd=demo_repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if baseline_out.returncode != 0:
        detail = baseline_out.stderr.strip() or baseline_out.stdout.strip()
        raise RuntimeError(f"Demo baseline init failed: {detail}")
    status_out = subprocess.run(
        [
            str(ml_python),
            "-m",
            "src.manage_registry",
            "--project-root",
            str(demo_repo),
            "--tracking-uri",
            DEMO_TRACKING_URI,
            "status",
        ],
        cwd=demo_repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    state = json.loads(status_out.stdout.splitlines()[-1])
    summary = {
        "status": "initialized",
        "demo_repo": str(demo_repo),
        "tracking_uri": DEMO_TRACKING_URI,
        "mlflow_dir": str(mlflow_dir),
        "production": state["production"],
    }
    atomic_write_json(workspace / ".runtime/demo/demo_info.json", summary)
    return summary


def _server_pid(mlflow_dir: Path) -> int | None:
    pid_file = mlflow_dir / "server.pid"
    if not pid_file.is_file():
        return None
    raw = pid_file.read_text().strip()
    if not raw.isdigit():
        return None
    pid = int(raw)
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    cwd_path = Path(f"/proc/{pid}/cwd")
    if not cmdline_path.is_file():
        return None
    cmdline = cmdline_path.read_bytes().decode(errors="replace")
    if "sqlite:///tracking.db" not in cmdline or str(DEMO_PORT) not in cmdline:
        return None
    if os.readlink(cwd_path) != str(mlflow_dir.resolve()):
        return None
    return pid


def _is_healthy() -> bool:
    try:
        with urlopen(f"{DEMO_TRACKING_URI}/health", timeout=2) as resp:
            return bool(resp.status == 200)
    except (URLError, TimeoutError, OSError):
        return False


def start_demo_mlflow(workspace: Path) -> dict[str, Any]:
    _, mlflow_dir, _ = _demo_paths(workspace)
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    (mlflow_dir / "artifacts").mkdir(exist_ok=True)
    existing = _server_pid(mlflow_dir)
    if existing is not None:
        if not _is_healthy():
            raise RuntimeError(f"Demo MLflow PID {existing} is unhealthy")
        return {"status": "already_running", "pid": existing, "tracking_uri": DEMO_TRACKING_URI}

    ml_python = resolve_ml_python(workspace)
    log_path = mlflow_dir / "server.log"
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    with log_path.open("ab") as log_file:
        proc = subprocess.Popen(
            [
                str(ml_python),
                "-m",
                "mlflow",
                "server",
                "--host",
                "127.0.0.1",
                "--port",
                str(DEMO_PORT),
                "--workers",
                "1",
                "--backend-store-uri",
                "sqlite:///tracking.db",
                "--serve-artifacts",
                "--artifacts-destination",
                "./artifacts",
            ],
            cwd=mlflow_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (mlflow_dir / "server.pid").write_text(f"{proc.pid}\n")
    for _ in range(60):
        if _is_healthy() and _server_pid(mlflow_dir) == proc.pid:
            return {"status": "started", "pid": proc.pid, "tracking_uri": DEMO_TRACKING_URI}
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    raise RuntimeError(f"Demo MLflow did not become ready. See {log_path}")


def stop_demo_mlflow(workspace: Path) -> dict[str, Any]:
    _, mlflow_dir, _ = _demo_paths(workspace)
    pid = _server_pid(mlflow_dir)
    if pid is not None:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(20):
            if _server_pid(mlflow_dir) is None:
                break
            time.sleep(0.5)
    (mlflow_dir / "server.pid").unlink(missing_ok=True)
    return {"status": "stopped"}


def status_demo_mlflow(workspace: Path) -> dict[str, Any]:
    _, mlflow_dir, _ = _demo_paths(workspace)
    pid = _server_pid(mlflow_dir)
    healthy = _is_healthy()
    return {"running": pid is not None and healthy, "pid": pid, "tracking_uri": DEMO_TRACKING_URI}


def corrupt_demo_fixture(workspace: Path) -> dict[str, Any]:
    demo_repo, _, backup_dir = _demo_paths(workspace)
    target = demo_repo / "data/drift/no_drift/current_features.csv"
    backup = backup_dir / "no_drift_current_features.csv"
    if not backup.is_file():
        _copy_if_exists(target, backup)
    target.write_text("corrupted,header\n1,2\n", encoding="utf-8")
    return {"status": "corrupted", "path": str(target)}


def restore_demo_fixture(workspace: Path) -> dict[str, Any]:
    demo_repo, _, backup_dir = _demo_paths(workspace)
    target = demo_repo / "data/drift/no_drift/current_features.csv"
    backup = backup_dir / "no_drift_current_features.csv"
    if not backup.is_file():
        raise FileNotFoundError(f"Backup missing: {backup}")
    _copy_if_exists(backup, target)
    return {"status": "restored", "path": str(target)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument(
        "command",
        choices=("init", "start", "stop", "status", "corrupt-fixture", "restore-fixture"),
    )
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    actions = {
        "init": init_demo,
        "start": start_demo_mlflow,
        "stop": stop_demo_mlflow,
        "status": status_demo_mlflow,
        "corrupt-fixture": corrupt_demo_fixture,
        "restore-fixture": restore_demo_fixture,
    }
    print(json.dumps(actions[args.command](workspace), ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
