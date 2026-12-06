"""Интеграционные тесты A/B Router на изолированном MLflow Tracking Server."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import mlflow.tracking._model_registry.utils as mr_utils
import mlflow.tracking._tracking_service.utils as ts_utils
import pytest
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.ab_api import create_app
from src.ab_assignment import assign_group
from src.ab_config import RouterSettings, build_experiment_config
from src.ab_models import resolve_current_pair
from src.ab_store import ABStore
from src.baseline import build_pipeline, feature_frame
from src.config import SCHEMA_VERSION
from src.data import prepare_records
from src.metrics import POSITIVE_CLASS
from src.registry import ALIAS, CHALLENGER, MODEL_NAME, PRODUCTION, STAGING, tracking_checksum
from src.schema import read_raw_csv

DATA_FINGERPRINT = "e9a65db7fbf2a6abc672cd8a870c8e8f4940ff0fa1c33a63df8f6b9810f490f2"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.name == "nt", reason="Run isolated MLflow integration test in WSL or Linux"
    ),
]


@pytest.fixture(autouse=True)
def _reset_mlflow_global_uris() -> Iterator[None]:
    prev_tracking = ts_utils._tracking_uri
    prev_registry = mr_utils._registry_uri
    try:
        yield
    finally:
        ts_utils._tracking_uri = prev_tracking
        mr_utils._registry_uri = prev_registry


def _sample_features() -> dict[str, object]:
    return {
        "age": 41,
        "job": "technician",
        "marital": "married",
        "education": "secondary",
        "default": "no",
        "balance": 850,
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "day": 12,
        "month": "may",
        "campaign": 1,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    }


def _setup_isolated_registry(
    tracking_uri: str, raw_csv: bytes
) -> tuple[MlflowClient, str, str, str, str, str]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    validation, _ = prepare_records(read_raw_csv(raw_csv), DATA_FINGERPRINT)
    features = feature_frame(validation)
    model_a = build_pipeline({"n_estimators": 4, "random_state": 42, "n_jobs": 1})
    model_b = build_pipeline({"n_estimators": 4, "random_state": 42, "n_jobs": 1})
    model_b.set_params(
        classifier=LGBMClassifier(n_estimators=4, random_state=42, n_jobs=1, verbosity=-1)
    )
    model_a.fit(features, validation["y"])
    model_b.fit(features, validation["y"])

    exp_id = client.create_experiment("isolated-ab-registry")
    client.create_registered_model(MODEL_NAME)
    training_fp = "f" * 64

    with mlflow.start_run(experiment_id=exp_id, run_name="baseline-a") as run_a:
        mlflow.sklearn.log_model(
            model_a,
            "model",
            signature=infer_signature(features, model_a.predict(features)),
            pip_requirements=[],
        )
        run_a_id = run_a.info.run_id
    src_a = client.get_run(run_a_id).info.artifact_uri.rstrip("/") + "/model"
    mv_a = client.create_model_version(
        name=MODEL_NAME,
        source=src_a,
        run_id=run_a_id,
        tags={
            "dataset": "bank-marketing",
            "data_fingerprint": DATA_FINGERPRINT,
            "schema_version": SCHEMA_VERSION,
            "positive_class": "1",
            "threshold": "0.5",
            "source_run_id": run_a_id,
        },
    )
    client.transition_model_version_stage(MODEL_NAME, mv_a.version, PRODUCTION)
    client.set_registered_model_alias(MODEL_NAME, ALIAS, mv_a.version)

    with mlflow.start_run(experiment_id=exp_id, run_name="candidate-b") as run_b:
        mlflow.sklearn.log_model(
            model_b,
            "serving_model",
            signature=infer_signature(features, model_b.predict(features)),
            pip_requirements=[],
        )
        run_b_id = run_b.info.run_id
    src_b = client.get_run(run_b_id).info.artifact_uri.rstrip("/") + "/serving_model"
    sha_b = tracking_checksum(f"runs:/{run_b_id}/serving_model/model.pkl")
    mv_b = client.create_model_version(
        name=MODEL_NAME,
        source=src_b,
        run_id=run_b_id,
        tags={
            "dataset": "bank-marketing",
            "data_fingerprint": DATA_FINGERPRINT,
            "schema_version": SCHEMA_VERSION,
            "positive_class": "1",
            "threshold": "0.5",
            "source_run_id": run_b_id,
            "model_role": "candidate",
            "model_sha256": sha_b,
            "training_fingerprint": training_fp,
            "eligible_for_staging": "true",
        },
    )
    client.transition_model_version_stage(MODEL_NAME, mv_b.version, STAGING)
    client.set_registered_model_alias(MODEL_NAME, CHALLENGER, mv_b.version)
    return client, str(mv_a.version), str(mv_b.version), run_a_id, run_b_id, training_fp


def _isolated_settings(tmp_path: Path, tracking_uri: str) -> RouterSettings:
    return RouterSettings(
        host="127.0.0.1",
        port=8000,
        db_path=tmp_path / "runtime" / "ab.sqlite3",
        tracking_uri=tracking_uri,
        model_name=MODEL_NAME,
        data_fingerprint=DATA_FINGERPRINT,
        schema_version=SCHEMA_VERSION,
        positive_class=POSITIVE_CLASS,
        threshold=0.5,
        assignment_seed=42,
        assignment_algorithm="sha256_mod_10000",
        max_content_length_bytes=65536,
        verify_topology_on_predict=True,
        demo_mlflow_experiment="isolated-ab-demo",
        evaluation_protocol_draft={},
    )


def test_end_to_end_routing_persistence_and_topology_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tracking_server: str,
    raw_csv: bytes,
) -> None:
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    client, ver_a, ver_b, _, _, _ = _setup_isolated_registry(tracking_server, raw_csv)
    settings = _isolated_settings(tmp_path, tracking_server)
    pair: dict[str, Any] = resolve_current_pair(client, settings)
    assert pair["production_version"] == ver_a
    assert pair["candidate_version"] == ver_b

    store = ABStore(settings.db_path)
    cfg = build_experiment_config(
        experiment_id="iso-50-50",
        experiment_type="demonstration",
        model_name=MODEL_NAME,
        production_version=pair["production_version"],
        candidate_version=pair["candidate_version"],
        production_run_id=pair["production_run_id"],
        candidate_run_id=pair["candidate_run_id"],
        production_sha256=pair["production_sha256"],
        candidate_sha256=pair["candidate_sha256"],
        data_fingerprint=DATA_FINGERPRINT,
        training_fingerprint=pair["training_fingerprint"],
        traffic_weight_a=50,
        traffic_weight_b=50,
        assignment_seed=42,
    )
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")

    app1 = create_app(settings=settings, preload=True)
    http1 = app1.test_client()
    assert http1.get("/ready").status_code == 200

    payloads = []
    for idx in range(20):
        resp = http1.post(
            "/predict",
            json={
                "experiment_id": cfg.experiment_id,
                "request_id": f"iso-req-{idx:03d}",
                "assignment_unit_id": f"fg-{idx:03d}",
                "row_id": f"iso-row-{idx:03d}",
                "features": {**_sample_features(), "age": 30 + (idx % 10)},
            },
        )
        assert resp.status_code == 200
        payloads.append(resp.get_json())

    groups = {item["group"] for item in payloads}
    assert groups == {"A", "B"}

    # Эмуляция перезапуска Flask поверх той же SQLite.
    app2 = create_app(settings=settings, preload=True)
    http2 = app2.test_client()
    replay = http2.post(
        "/predict",
        json={
            "experiment_id": cfg.experiment_id,
            "request_id": "iso-req-000",
            "assignment_unit_id": "fg-000",
            "row_id": "iso-row-000",
            "features": {**_sample_features(), "age": 30},
        },
    )
    assert replay.status_code == 200
    assert replay.get_json() == payloads[0]
    assert (
        http2.get(f"/experiments/{cfg.experiment_id}/stats").get_json()["successful_predictions"]
        == 20
    )

    # Изменение топологии Registry на лету (удаление challenger) останавливает /predict с 503.
    client.delete_registered_model_alias(MODEL_NAME, CHALLENGER)
    drift_resp = http2.post(
        "/predict",
        json={
            "experiment_id": cfg.experiment_id,
            "request_id": "iso-req-drift",
            "assignment_unit_id": "fg-drift",
            "features": _sample_features(),
        },
    )
    assert drift_resp.status_code == 503
    assert drift_resp.get_json()["code"] == "registry_topology_changed"


def test_scenario_6_damaged_model_artifact_returns_503_without_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tracking_server: str,
    raw_csv: bytes,
) -> None:
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    client, _, _, _, run_b_id, _ = _setup_isolated_registry(tracking_server, raw_csv)
    settings = _isolated_settings(tmp_path, tracking_server)
    pair = resolve_current_pair(client, settings)

    store = ABStore(settings.db_path)
    cfg = build_experiment_config(
        experiment_id="iso-broken-b",
        experiment_type="demonstration",
        model_name=MODEL_NAME,
        production_version=pair["production_version"],
        candidate_version=pair["candidate_version"],
        production_run_id=pair["production_run_id"],
        candidate_run_id=pair["candidate_run_id"],
        production_sha256=pair["production_sha256"],
        candidate_sha256=pair["candidate_sha256"],
        data_fingerprint=DATA_FINGERPRINT,
        training_fingerprint=pair["training_fingerprint"],
        traffic_weight_a=50,
        traffic_weight_b=50,
        assignment_seed=42,
    )
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")

    # Повреждаем model.pkl модели B в изолированном artifact store (рабочий :5000 не затронут).
    artifact_matches = list(tmp_path.rglob(f"{run_b_id}/artifacts/serving_model/model.pkl"))
    assert len(artifact_matches) == 1
    artifact_matches[0].write_bytes(b"corrupted-model-bytes")

    app = create_app(settings=settings, preload=True)
    http = app.test_client()
    assert http.get("/ready").status_code == 503

    unit_b = next(f"fg-{i}" for i in range(1000) if assign_group(cfg, f"fg-{i}").group == "B")
    resp = http.post(
        "/predict",
        json={
            "experiment_id": cfg.experiment_id,
            "request_id": "iso-broken-req",
            "assignment_unit_id": unit_b,
            "features": _sample_features(),
        },
    )
    assert resp.status_code == 503
    assert resp.get_json()["code"] == "service_unavailable"
    assert store.stats(cfg.experiment_id)["successful_predictions"] == 0
    assert store.stats(cfg.experiment_id)["failed_requests"] == 1
