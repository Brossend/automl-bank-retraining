"""Интеграционная проверка на встроенной фикстуре scikit-learn."""

import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import mlflow
import mlflow.sklearn
import pytest
from mlflow import MlflowClient
from pycaret.classification import ClassificationExperiment
from sklearn.datasets import load_breast_cancer

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.name == "nt", reason="Run the tracking server smoke in WSL or Linux"),
]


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


def test_pycaret_autolog_and_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tracking_server: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_server)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", tracking_server)
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    fixture = load_breast_cancer(as_frame=True)
    sample = fixture.frame.iloc[:160, [0, 1, 2, 3, -1]]
    experiment = ClassificationExperiment()
    experiment.setup(
        sample,
        target="target",
        session_id=42,
        fold=2,
        n_jobs=1,
        html=False,
        verbose=False,
        log_experiment=True,
        experiment_name="stage1-smoke",
        log_plots=False,
    )
    model = experiment.compare_models(include=["lr", "dt"], sort="F1", verbose=False)
    model_path = str(tmp_path / "toy-model")
    _, model_file = experiment.save_model(model, model_path, verbose=False)
    assert Path(model_file).stat().st_size > 0
    mlflow.end_run()

    client = MlflowClient(tracking_uri=tracking_server, registry_uri=tracking_server)
    tracked_experiment = client.get_experiment_by_name("stage1-smoke")
    assert tracked_experiment is not None
    runs = client.search_runs([tracked_experiment.experiment_id])
    model_runs = [run for run in runs if run.data.metrics and run.data.params]
    assert len(model_runs) >= 2
    for run in model_runs:
        assert run.info.status == "FINISHED"
        assert "F1" in run.data.metrics

    assert any(
        artifact.path == "model"
        for run in model_runs
        for artifact in client.list_artifacts(run.info.run_id)
    )

    # Comparison runs log CV estimators. Export the fitted pipeline for serving.
    fitted_pipeline = experiment.load_model(model_path, verbose=False)
    features = sample.drop(columns=["target"]).head(3)
    expected = fitted_pipeline.predict(features).tolist()
    with mlflow.start_run(experiment_id=tracked_experiment.experiment_id, run_name="serving"):
        serving_model = mlflow.sklearn.log_model(
            fitted_pipeline,
            artifact_path="model",
            input_example=features,
        )

    name = "stage1-toy-model"
    production = mlflow.register_model(serving_model.model_uri, name)
    staging = mlflow.register_model(serving_model.model_uri, name)
    client.transition_model_version_stage(name, production.version, "Production")
    client.transition_model_version_stage(name, staging.version, "Staging")
    assert client.get_model_version(name, production.version).current_stage == "Production"
    assert client.get_model_version(name, staging.version).current_stage == "Staging"

    client.set_registered_model_alias(name, "champion", production.version)
    client.set_registered_model_alias(name, "candidate", staging.version)
    assert client.get_model_version_by_alias(name, "champion").version == production.version
    assert client.get_model_version_by_alias(name, "candidate").version == staging.version
    loaded = mlflow.sklearn.load_model(f"models:/{name}@candidate")
    assert loaded.predict(features).tolist() == expected
    assert mlflow.active_run() is None
