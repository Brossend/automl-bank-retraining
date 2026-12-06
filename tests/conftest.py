"""Небольшая локальная фикстура со схемой исходного CSV."""

import csv
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest


@pytest.fixture
def raw_rows() -> list[list[str]]:
    rows = [
        [
            "35",
            "management",
            "single",
            "unknown",
            "no",
            str(index - 100),
            "yes",
            "no",
            "unknown",
            "5",
            "may",
            "120",
            "1",
            "-1",
            "0",
            "unknown",
            "yes" if index % 2 else "no",
        ]
        for index in range(160)
    ]
    repeated = rows[0].copy()
    repeated[11] = "121"
    repeated[-1] = "yes"
    return [*rows, repeated, rows[0].copy()]


def make_csv(
    rows: list[list[str]], columns: tuple[str, ...] | None = None, newline: str = "\n"
) -> bytes:
    if columns is None:
        from src.schema import RAW_COLUMNS

        columns = RAW_COLUMNS
    buffer = StringIO()
    writer = csv.writer(buffer, delimiter=";", lineterminator=newline)
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


@pytest.fixture
def raw_csv(raw_rows: list[list[str]]) -> bytes:
    return make_csv(raw_rows)


@pytest.fixture
def tracking_server(tmp_path: Path) -> Iterator[str]:
    with socket.socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    uri = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "server.log"
    with log_path.open("wb") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mlflow",
                "server",
                "--backend-store-uri",
                "sqlite:///tracking.db",
                "--serve-artifacts",
                "--artifacts-destination",
                "./artifacts",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
            ],
            cwd=tmp_path,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 45
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(f"{uri}/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.2)
            else:
                pytest.fail(log_path.read_text(errors="replace"))
            yield uri
        finally:
            if sys.platform != "win32" and server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=10)
