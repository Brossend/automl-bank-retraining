"""Тесты Flask HTTP REST API маршрутизатора A/B."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from flask.testing import FlaskClient
from lightgbm import LGBMClassifier

from src.ab_api import create_app
from src.ab_assignment import assign_group, compute_bucket
from src.ab_config import ExperimentConfig, RouterSettings, build_experiment_config
from src.ab_models import LoadedModel, ModelBundle, ModelUnavailableError, RouterModelCache
from src.ab_service import ABRouterService
from src.ab_store import ABStore
from src.baseline import build_pipeline, feature_frame
from src.config import SCHEMA_VERSION
from src.data import prepare_records
from src.inference import predict
from src.manage_ab import main as manage_ab
from src.metrics import POSITIVE_CLASS
from src.registry import MODEL_NAME
from src.schema import FEATURE_COLUMNS, read_raw_csv

DATA_FINGERPRINT = "e9a65db7fbf2a6abc672cd8a870c8e8f4940ff0fa1c33a63df8f6b9810f490f2"


def _valid_features() -> dict[str, object]:
    return {
        "age": 35,
        "job": "management",
        "marital": "single",
        "education": "tertiary",
        "default": "no",
        "balance": 1200,
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "may",
        "campaign": 2,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    }


class _CountingCache(RouterModelCache):
    """Тестовый кеш, считающий обращения к загрузке без MLflow-сервера."""

    def __init__(
        self,
        bundle: ModelBundle,
        *,
        fail_load: bool = False,
        fail_model_b: bool = False,
    ) -> None:
        self.bundle = bundle
        self.fail_load = fail_load
        self.fail_model_b = fail_model_b
        self.load_calls = 0
        self._loaded: dict[str, ModelBundle] = {}

    def preload(self, config: ExperimentConfig) -> ModelBundle:
        self.load_calls += 1
        if self.fail_load:
            raise ModelUnavailableError("Simulated unavailable bundle")
        self._loaded[config.experiment_id] = self.bundle
        return self.bundle

    def get_bundle(self, config: ExperimentConfig) -> ModelBundle:
        bundle = self._loaded.get(config.experiment_id)
        if bundle is None:
            bundle = self.preload(config)
        if self.fail_model_b:
            broken_pipeline: Any = None
            broken_b = LoadedModel(
                model_name=bundle.model_b.model_name,
                version=bundle.model_b.version,
                run_id=bundle.model_b.run_id,
                sha256=bundle.model_b.sha256,
                threshold=bundle.model_b.threshold,
                pipeline=broken_pipeline,
            )
            return ModelBundle(
                experiment_id=bundle.experiment_id,
                config_fingerprint=bundle.config_fingerprint,
                model_a=bundle.model_a,
                model_b=broken_b,
            )
        return bundle


def _fit_demo_pipelines(raw_csv: bytes) -> tuple[Any, Any]:
    validation, _ = prepare_records(read_raw_csv(raw_csv), DATA_FINGERPRINT)
    features = feature_frame(validation)
    pipe_a = build_pipeline({"n_estimators": 5, "random_state": 42, "n_jobs": 1})
    pipe_b = build_pipeline({"n_estimators": 5, "random_state": 42, "n_jobs": 1})
    pipe_b.set_params(
        classifier=LGBMClassifier(n_estimators=5, random_state=42, n_jobs=1, verbosity=-1)
    )
    pipe_a.fit(features, validation["y"])
    pipe_b.fit(features, validation["y"])
    return pipe_a, pipe_b


def _test_settings(tmp_path: Path) -> RouterSettings:
    return RouterSettings(
        host="127.0.0.1",
        port=8000,
        db_path=tmp_path / "ab" / "experiments.sqlite3",
        tracking_uri="http://127.0.0.1:59999",
        model_name=MODEL_NAME,
        data_fingerprint=DATA_FINGERPRINT,
        schema_version=SCHEMA_VERSION,
        positive_class=POSITIVE_CLASS,
        threshold=0.5,
        assignment_seed=42,
        assignment_algorithm="sha256_mod_10000",
        max_content_length_bytes=4096,
        verify_topology_on_predict=True,
        demo_mlflow_experiment="bank-marketing-ab-router-demo",
        evaluation_protocol_draft={},
    )


def _demo_config(experiment_id: str = "demo-50-50") -> ExperimentConfig:
    return build_experiment_config(
        experiment_id=experiment_id,
        experiment_type="demonstration",
        model_name=MODEL_NAME,
        production_version="1",
        candidate_version="2",
        production_run_id="a" * 32,
        candidate_run_id="b" * 32,
        production_sha256="c" * 64,
        candidate_sha256="d" * 64,
        data_fingerprint=DATA_FINGERPRINT,
        training_fingerprint="e" * 64,
        traffic_weight_a=50,
        traffic_weight_b=50,
        assignment_seed=42,
    )


def _build_bundle(config: ExperimentConfig, raw_csv: bytes) -> ModelBundle:
    pipe_a, pipe_b = _fit_demo_pipelines(raw_csv)
    return ModelBundle(
        experiment_id=config.experiment_id,
        config_fingerprint=config.config_fingerprint,
        model_a=LoadedModel(
            model_name=MODEL_NAME,
            version="1",
            run_id="a" * 32,
            sha256="c" * 64,
            threshold=0.5,
            pipeline=pipe_a,
        ),
        model_b=LoadedModel(
            model_name=MODEL_NAME,
            version="2",
            run_id="b" * 32,
            sha256="d" * 64,
            threshold=0.5,
            pipeline=pipe_b,
        ),
    )


def _find_unit_for_group(config: ExperimentConfig, target_group: str) -> str:
    for i in range(1000):
        unit = f"unit-{i}"
        if assign_group(config, unit).group == target_group:
            return unit
    raise AssertionError(f"Could not find unit for group {target_group}")


def test_api_traffic_changes_keep_assignments_and_export_inputs(
    tmp_path: Path, raw_csv: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = _test_settings(tmp_path)
    cfg = _demo_config()
    store = ABStore(settings.db_path)
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")
    cache = _CountingCache(_build_bundle(cfg, raw_csv))
    client = create_app(
        settings=settings, service=ABRouterService(settings, store, cache)
    ).test_client()
    admin = ["--root", str(Path(__file__).resolve().parents[1]), "--db-path", str(settings.db_path)]
    exp = ["--experiment-id", cfg.experiment_id]
    expected_groups = ["B", "A", "A", "B", "B", "A"]
    weights = [(50, 50), (70, 30), (90, 10), (50, 50), (0, 100), (100, 0)]

    def unit_between(low: int, high: int, prefix: str) -> str:
        return next(
            f"{prefix}-{i}"
            for i in range(1000)
            if low <= compute_bucket(cfg.experiment_id, cfg.assignment_seed, f"{prefix}-{i}") < high
        )

    first_unit = unit_between(5000, 7000, "first")
    features = _valid_features()

    def post(request_id: str, unit: str) -> dict[str, Any]:
        response = client.post(
            "/predict",
            json={
                "experiment_id": cfg.experiment_id,
                "request_id": request_id,
                "assignment_unit_id": unit,
                "features": features,
            },
        )
        assert response.status_code == 200
        body: dict[str, Any] = response.get_json()
        return body

    baseline = post("initial", first_unit)
    assert baseline["group"] == "B"
    for version, ((a, b), group) in enumerate(zip(weights, expected_groups, strict=True), 1):
        code = manage_ab([*admin, "set-traffic", *exp, "--weight-a", str(a), "--weight-b", str(b)])
        assert code == 0
        result = json.loads(capsys.readouterr().out)
        assert result["status"] == ("reused" if version == 1 else "updated")
        assert result["experiment"]["config_version"] == version
        low, high = (7500, 9000) if a == 90 else (5000, 7000)
        assert post(f"new-{version}", unit_between(low, high, str(version)))["group"] == group
        assert post(f"sticky-{version}", first_unit)["group"] == "B"
        assert post("initial", first_unit) == baseline

    assert manage_ab([*admin, "traffic-history", *exp]) == 0
    history = json.loads(capsys.readouterr().out)["history"]
    assert [
        (row["config"]["traffic_weight_a"], row["config"]["traffic_weight_b"]) for row in history
    ] == weights
    assert all(row["effective_at_utc"] for row in history)
    restarted = ABStore(settings.db_path)
    assert restarted.traffic_history(cfg.experiment_id) == history
    assert (
        restarted.routing_assignment(
            restarted.get_experiment(cfg.experiment_id).config, first_unit
        ).group
        == "B"
    )
    assert restarted.get_experiment(cfg.experiment_id).config.traffic_weight_a == 100

    output = tmp_path / "inputs.jsonl"
    assert manage_ab([*admin, "export-inputs", *exp, "--output", str(output)]) == 0
    rows = {row["request_id"]: row for row in map(json.loads, output.read_text().splitlines())}
    assert len(rows) == 13
    assert all(
        row["features"] == features and row["schema_version"] == SCHEMA_VERSION
        for row in rows.values()
    )
    last = rows["sticky-6"]
    assert last["model_version"] == "2" and last["assigned_group"] == "B"
    assert last["assignment_configuration_fingerprint"] == baseline["config_fingerprint"]
    assert last["configuration_fingerprint"] == history[-1]["config"]["config_fingerprint"]
    assert last["created_at_utc"]


def test_api_retries_inflight_prediction_when_admin_changes_weights(
    tmp_path: Path, raw_csv: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _test_settings(tmp_path)
    cfg = _demo_config()
    store = ABStore(settings.db_path)
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")
    bundle = _build_bundle(cfg, raw_csv)
    app = create_app(
        settings=settings, service=ABRouterService(settings, store, _CountingCache(bundle))
    )
    started, updated = Event(), Event()
    models: list[object] = []

    def paused_predict(model: Any, features: dict[str, object], threshold: float) -> Any:
        models.append(model)
        if len(models) == 1:
            started.set()
            assert updated.wait(timeout=10)
        return predict(model, features, threshold)

    def request() -> Any:
        return app.test_client().post(
            "/predict",
            json={
                "experiment_id": cfg.experiment_id,
                "request_id": "inflight",
                "assignment_unit_id": _find_unit_for_group(cfg, "B"),
                "features": _valid_features(),
            },
        )

    monkeypatch.setattr("src.ab_service.predict", paused_predict)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(request)
        try:
            assert started.wait(timeout=10)
            new, _ = ABStore(settings.db_path).set_traffic_weights(cfg.experiment_id, 100, 0)
        finally:
            updated.set()
        response = future.result(timeout=10)
    assert response.status_code == 200
    assert models == [bundle.model_b.pipeline, bundle.model_a.pipeline]
    assert response.json["config_fingerprint"] == new.config.config_fingerprint
    assert response.json["group"] == "A"
    assert store.stats(cfg.experiment_id)["successful_predictions"] == 1


def test_api_routes_predict_both_models_idempotency_and_no_reload(
    tmp_path: Path, raw_csv: bytes
) -> None:
    settings = _test_settings(tmp_path)
    cfg = _demo_config()
    store = ABStore(settings.db_path)
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")

    cache = _CountingCache(_build_bundle(cfg, raw_csv))
    service = ABRouterService(settings, store, cache)
    app = create_app(settings=settings, service=service, preload=True)
    client: FlaskClient = app.test_client()

    assert cache.load_calls == 1
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200

    exp_resp = client.get(f"/experiments/{cfg.experiment_id}")
    assert exp_resp.status_code == 200
    assert exp_resp.get_json()["production_version"] == "1"
    assert exp_resp.get_json()["candidate_version"] == "2"

    unit_a = _find_unit_for_group(cfg, "A")
    unit_b = _find_unit_for_group(cfg, "B")
    features = _valid_features()

    resp_a = client.post(
        "/predict",
        json={
            "experiment_id": cfg.experiment_id,
            "request_id": "req-a-1",
            "assignment_unit_id": unit_a,
            "row_id": "row-a-1",
            "features": features,
        },
    )
    assert resp_a.status_code == 200
    body_a = resp_a.get_json()
    assert set(body_a) == {
        "experiment_id",
        "request_id",
        "group",
        "model_name",
        "model_version",
        "prediction",
        "probability_yes",
        "threshold",
        "config_fingerprint",
    }
    assert body_a["group"] == "A"
    assert body_a["model_version"] == "1"
    assert body_a["threshold"] == 0.5
    assert body_a["prediction"] in (0, 1)
    assert 0.0 <= float(body_a["probability_yes"]) <= 1.0

    resp_b = client.post(
        "/predict",
        json={
            "experiment_id": cfg.experiment_id,
            "request_id": "req-b-1",
            "assignment_unit_id": unit_b,
            "row_id": "row-b-1",
            "features": features,
        },
    )
    assert resp_b.status_code == 200
    body_b = resp_b.get_json()
    assert body_b["group"] == "B"
    assert body_b["model_version"] == "2"
    assert body_b["prediction"] in (0, 1)
    assert 0.0 <= float(body_b["probability_yes"]) <= 1.0

    # Идемпотентный повтор не перевыполняет модель и не плодит записи.
    replay = client.post(
        "/predict",
        json={
            "experiment_id": cfg.experiment_id,
            "request_id": "req-b-1",
            "assignment_unit_id": unit_b,
            "row_id": "row-b-1",
            "features": features,
        },
    )
    assert replay.status_code == 200
    assert replay.get_json() == body_b
    assert cache.load_calls == 1

    stats_resp = client.get(f"/experiments/{cfg.experiment_id}/stats")
    assert stats_resp.status_code == 200
    stats = stats_resp.get_json()
    assert stats["successful_predictions"] == 2
    assert stats["groups"] == {"A": 1, "B": 1}
    assert stats["by_model_version"] == {"1": 1, "2": 1}


def test_api_validation_and_conflict_errors(tmp_path: Path, raw_csv: bytes) -> None:
    settings = _test_settings(tmp_path)
    cfg = _demo_config()
    store = ABStore(settings.db_path)
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")

    service = ABRouterService(settings, store, _CountingCache(_build_bundle(cfg, raw_csv)))
    app = create_app(settings=settings, service=service, preload=True)
    client: FlaskClient = app.test_client()

    valid_features = _valid_features()
    unit_a = _find_unit_for_group(cfg, "A")

    # 1. Пропущен признак
    missing_feat = dict(valid_features)
    missing_feat.pop("month")
    assert (
        client.post(
            "/predict",
            json={
                "experiment_id": cfg.experiment_id,
                "request_id": "err-missing",
                "assignment_unit_id": unit_a,
                "features": missing_feat,
            },
        ).status_code
        == 422
    )

    # 2. Утечка duration или target y запрещена
    for forbidden_key, forbidden_val in (("duration", 120), ("y", "yes")):
        bad_features = {**valid_features, forbidden_key: forbidden_val}
        resp = client.post(
            "/predict",
            json={
                "experiment_id": cfg.experiment_id,
                "request_id": f"err-{forbidden_key}",
                "assignment_unit_id": unit_a,
                "features": bad_features,
            },
        )
        assert resp.status_code == 422

    # 3. Неверный тип и неизвестная категория
    bad_type = {**valid_features, "age": "35"}
    bad_bool = {**valid_features, "age": True}
    bad_cat = {**valid_features, "job": "astronaut"}
    for idx, feat in enumerate((bad_type, bad_bool, bad_cat)):
        assert (
            client.post(
                "/predict",
                json={
                    "experiment_id": cfg.experiment_id,
                    "request_id": f"err-schema-{idx}",
                    "assignment_unit_id": unit_a,
                    "features": feat,
                },
            ).status_code
            == 422
        )

    # 4. Битый JSON и слишком большое тело
    assert (
        client.post(
            "/predict",
            data=b"{bad json",
            content_type="application/json",
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/predict",
            data="not json",
            content_type="text/plain",
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/predict",
            data=b"x" * 5000,
            content_type="application/json",
        ).status_code
        == 413
    )

    # 5. Несуществующий эксперимент -> 404
    assert (
        client.post(
            "/predict",
            json={
                "experiment_id": "unknown-exp",
                "request_id": "err-404",
                "assignment_unit_id": unit_a,
                "features": valid_features,
            },
        ).status_code
        == 404
    )
    assert client.get("/experiments/unknown-exp").status_code == 404

    # 6. Конфликт 409 при повторном request_id с другими признаками
    assert (
        client.post(
            "/predict",
            json={
                "experiment_id": cfg.experiment_id,
                "request_id": "ok-first",
                "assignment_unit_id": unit_a,
                "features": valid_features,
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/predict",
            json={
                "experiment_id": cfg.experiment_id,
                "request_id": "ok-first",
                "assignment_unit_id": unit_a,
                "features": {**valid_features, "age": 41},
            },
        ).status_code
        == 409
    )

    # 7. Закрытый эксперимент -> 409
    store.set_status(cfg.experiment_id, "closed")
    assert (
        client.post(
            "/predict",
            json={
                "experiment_id": cfg.experiment_id,
                "request_id": "after-close",
                "assignment_unit_id": unit_a,
                "features": valid_features,
            },
        ).status_code
        == 409
    )


def test_unavailable_model_returns_503_without_fallback_to_a(
    tmp_path: Path, raw_csv: bytes
) -> None:
    settings = _test_settings(tmp_path)
    cfg = _demo_config()
    store = ABStore(settings.db_path)
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")

    # Кеш не загружает бандл вообще -> /ready и /predict отдают 503
    failing_service = ABRouterService(
        settings,
        store,
        _CountingCache(_build_bundle(cfg, raw_csv), fail_load=True),
    )
    failing_app = create_app(settings=settings, service=failing_service, preload=True)
    failing_client = failing_app.test_client()
    assert failing_client.get("/ready").status_code == 503

    unit_b = _find_unit_for_group(cfg, "B")
    # Модель B сломана: запрос в группу B должен упасть с 503 без fallback на модель A.
    broken_b_service = ABRouterService(
        settings,
        store,
        _CountingCache(_build_bundle(cfg, raw_csv), fail_model_b=True),
    )
    broken_b_app = create_app(settings=settings, service=broken_b_service, preload=True)
    broken_b_client = broken_b_app.test_client()
    resp = broken_b_client.post(
        "/predict",
        json={
            "experiment_id": cfg.experiment_id,
            "request_id": "broken-b-1",
            "assignment_unit_id": unit_b,
            "features": _valid_features(),
        },
    )
    assert resp.status_code == 503
    assert resp.get_json()["code"] == "service_unavailable"
    assert store.stats(cfg.experiment_id)["successful_predictions"] == 0
    assert store.stats(cfg.experiment_id)["failed_requests"] == 1


def test_ab_router_never_imports_holdout_loader() -> None:
    root = Path(__file__).resolve().parents[1]
    ab_files = [
        root / "src/ab_config.py",
        root / "src/ab_assignment.py",
        root / "src/ab_store.py",
        root / "src/ab_models.py",
        root / "src/ab_service.py",
        root / "src/ab_api.py",
        root / "src/manage_ab.py",
    ]
    for path in ab_files:
        text = path.read_text(encoding="utf-8")
        assert "HOLDOUT_DIR" not in text
        assert "holdout.csv" not in text
        assert len(FEATURE_COLUMNS) == 15


def test_api_evaluation_requires_row_id_and_rejects_rowid_conflict(
    tmp_path: Path, raw_csv: bytes
) -> None:
    settings = _test_settings(tmp_path)
    eval_cfg = build_experiment_config(
        experiment_id="eval-contract-test",
        experiment_type="evaluation",
        model_name=MODEL_NAME,
        production_version="1",
        candidate_version="2",
        production_run_id="a" * 32,
        candidate_run_id="b" * 32,
        production_sha256="c" * 64,
        candidate_sha256="d" * 64,
        data_fingerprint=DATA_FINGERPRINT,
        training_fingerprint="e" * 64,
        traffic_weight_a=50,
        traffic_weight_b=50,
        assignment_seed=42,
    )
    store = ABStore(settings.db_path)
    store.create_experiment(eval_cfg)
    store.set_status(eval_cfg.experiment_id, "active")

    service = ABRouterService(settings, store, _CountingCache(_build_bundle(eval_cfg, raw_csv)))
    app = create_app(settings=settings, service=service, preload=True)
    client: FlaskClient = app.test_client()

    features = _valid_features()
    # Для evaluation row_id обязателен -> 422
    no_row = client.post(
        "/predict",
        json={
            "experiment_id": eval_cfg.experiment_id,
            "request_id": "eval-req-1",
            "assignment_unit_id": "fg-eval-1",
            "features": features,
        },
    )
    assert no_row.status_code == 422

    ok_resp = client.post(
        "/predict",
        json={
            "experiment_id": eval_cfg.experiment_id,
            "request_id": "eval-req-1",
            "row_id": "row-eval-1",
            "assignment_unit_id": "fg-eval-1",
            "features": features,
        },
    )
    assert ok_resp.status_code == 200

    # Изменение row_id при повторе request_id -> 409
    bad_row = client.post(
        "/predict",
        json={
            "experiment_id": eval_cfg.experiment_id,
            "request_id": "eval-req-1",
            "row_id": "row-eval-other",
            "assignment_unit_id": "fg-eval-1",
            "features": features,
        },
    )
    assert bad_row.status_code == 409
    assert bad_row.get_json()["code"] == "request_conflict"
