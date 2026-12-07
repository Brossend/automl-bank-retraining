"""Модульные тесты SQLite-хранилища A/B-экспериментов, идемпотентности и конкурентности."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from src.ab_assignment import assign_group
from src.ab_config import ABConfigError, ExperimentConfig, build_experiment_config
from src.ab_store import (
    ABStore,
    ExperimentConflictError,
    ExperimentNotFoundError,
    RequestConflictError,
    StoreError,
)
from src.integrity import canonical_json, fingerprint
from src.registry import MODEL_NAME
from src.schema import FEATURE_COLUMNS

DATA_FINGERPRINT = "e9a65db7fbf2a6abc672cd8a870c8e8f4940ff0fa1c33a63df8f6b9810f490f2"


def _make_config(
    *,
    experiment_id: str = "store-demo-50-50",
    weight_a: int = 50,
    weight_b: int = 50,
) -> ExperimentConfig:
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
        traffic_weight_a=weight_a,
        traffic_weight_b=weight_b,
        assignment_seed=42,
    )


def test_store_schema_wal_and_experiment_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "ab" / "experiments.sqlite3"
    store = ABStore(db_path)

    with sqlite3.connect(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    assert str(mode).lower() == "wal"
    assert {"experiments", "assignments", "predictions", "request_failures"}.issubset(tables)

    cfg = _make_config()
    created, reused = store.create_experiment(cfg)
    assert created.status == "created"
    assert reused is False

    same, reused_again = store.create_experiment(cfg)
    assert reused_again is True
    assert same.config.config_fingerprint == cfg.config_fingerprint

    conflicting = _make_config(weight_a=70, weight_b=30)
    with pytest.raises(ExperimentConflictError):
        store.create_experiment(conflicting)

    active, act_reused = store.set_status(cfg.experiment_id, "active")
    assert active.status == "active"
    assert active.activated_at_utc is not None
    assert act_reused is False

    closed, close_reused = store.set_status(cfg.experiment_id, "closed")
    assert closed.status == "closed"
    assert close_reused is False

    with pytest.raises(ExperimentConflictError):
        store.set_status(cfg.experiment_id, "active")
    with pytest.raises(ExperimentNotFoundError):
        store.get_experiment("missing-exp")


@pytest.mark.parametrize(("a", "b"), [(40, 61), (101, -1), (True, 99), (49.5, 50.5)])
def test_store_rejects_invalid_weights(tmp_path: Path, a: int, b: int) -> None:
    store = ABStore(tmp_path / "routing.sqlite3")
    demo = _make_config()
    store.create_experiment(demo)
    with pytest.raises(ABConfigError, match="summing to 100"):
        store.set_traffic_weights(demo.experiment_id, a, b)
    assert len(store.traffic_history(demo.experiment_id)) == 1


def test_concurrent_updates_are_serialized_and_evaluation_is_immutable(tmp_path: Path) -> None:
    store = ABStore(tmp_path / "routing.sqlite3")
    demo = _make_config()
    evaluation = build_experiment_config(
        **{
            **demo.canonical_payload(),
            "experiment_type": "evaluation",
            "experiment_id": "evaluation",
        }
    )
    for config in (demo, evaluation):
        store.create_experiment(config)
        store.set_status(config.experiment_id, "active")

    def change(weight_a: int) -> int:
        updated, reused = store.set_traffic_weights(demo.experiment_id, weight_a, 100 - weight_a)
        assert not reused
        return updated.config.config_version

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sorted(pool.map(change, [65, 70, 90, 0])) == [2, 3, 4, 5]
    history = store.traffic_history(demo.experiment_id)
    assert [row["config"]["config_version"] for row in history] == [1, 2, 3, 4, 5]
    assert (
        store.get_experiment(demo.experiment_id).config.public_document() == history[-1]["config"]
    )
    assert store.create_experiment(demo)[1]
    for weights in [(50, 50), (90, 10)]:
        with pytest.raises(ExperimentConflictError, match="immutable"):
            store.set_traffic_weights(evaluation.experiment_id, *weights)
    assert store.get_experiment(evaluation.experiment_id).config == evaluation
    store.set_status(evaluation.experiment_id, "closed")
    store.log_failure(
        experiment_id=evaluation.experiment_id,
        request_id="late",
        assignment_unit_id=None,
        error_code="experiment_inactive",
        http_status=409,
        message="late request",
    )
    assert store.closed_snapshot(evaluation.experiment_id).failed_requests == 0
    store.set_status(demo.experiment_id, "closed")
    with pytest.raises(ExperimentConflictError, match="immutable"):
        store.set_traffic_weights(demo.experiment_id, 0, 100)


def test_legacy_migration_preserves_unknown_inputs_and_new_json(tmp_path: Path) -> None:
    database = tmp_path / "legacy.sqlite3"
    store = ABStore(database)
    cfg = _make_config()
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")
    feature_path = Path(__file__).resolve().parents[1] / "config/baseline-example.json"
    features = json.loads(feature_path.read_bytes())
    kwargs: dict[str, Any] = dict(
        config=cfg,
        assignment_unit_id="unit",
        assignment=assign_group(cfg, "unit"),
        input_fingerprint=fingerprint(features),
        prediction=1,
        probability_yes=0.75,
        latency_ms=3.0,
    )
    old, _ = store.save_prediction(**kwargs, request_id="old", row_id="old-row")
    with sqlite3.connect(database) as conn:
        conn.execute("DROP TABLE prediction_inputs")
        conn.execute("DROP TABLE traffic_config_history")

    assert ABStore(database, read_only=True).get_experiment(cfg.experiment_id).config == cfg
    with sqlite3.connect(database) as conn:
        assert not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'prediction_inputs'"
        ).fetchone()
    migrated = ABStore(database)
    assert migrated.save_prediction(
        **kwargs, request_id="old", row_id="old-row", features=features
    ) == (old, True)
    migrated.save_prediction(**kwargs, request_id="new", row_id="new-row", features=features)
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT features_json FROM prediction_inputs").fetchall() == [
            (canonical_json(features),),
        ]

    out = tmp_path / "inputs.jsonl"
    result = migrated.export_inputs(cfg.experiment_id, out)
    rows = {row["request_id"]: row for row in map(json.loads, out.read_text().splitlines())}
    assert result["rows_with_features"] == result["rows_without_features"] == 1
    assert rows["old"]["features"] is None and rows["old"]["schema_version"] is None
    assert (
        rows["new"]["features"] == features and rows["new"]["schema_version"] == cfg.schema_version
    )
    joined = tmp_path / "input_log.csv"
    migrated.export_joined_inputs(cfg.experiment_id, {"old-row": features}, joined)
    assert len(joined.read_text().splitlines()) == 3


def test_store_idempotency_conflicts_and_unit_stability(tmp_path: Path) -> None:
    store = ABStore(tmp_path / "experiments.sqlite3")
    cfg = _make_config()
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")
    assignment = assign_group(cfg, "unit-100")

    saved, idempotent = store.save_prediction(
        config=cfg,
        request_id="req-1",
        row_id="row-1",
        assignment_unit_id="unit-100",
        assignment=assignment,
        input_fingerprint="1" * 64,
        prediction=0,
        probability_yes=0.25,
        latency_ms=3.4,
    )
    assert idempotent is False
    assert saved.assigned_group == assignment.group

    replay, idempotent_replay = store.save_prediction(
        config=cfg,
        request_id="req-1",
        row_id="row-1",
        assignment_unit_id="unit-100",
        assignment=assignment,
        input_fingerprint="1" * 64,
        prediction=1,
        probability_yes=0.95,
        latency_ms=9.9,
    )
    assert idempotent_replay is True
    assert replay.prediction == 0
    assert replay.probability_yes == 0.25

    with pytest.raises(RequestConflictError):
        store.lookup_prediction(cfg.experiment_id, "req-1", "unit-100", "2" * 64)
    with pytest.raises(RequestConflictError):
        store.save_prediction(
            config=cfg,
            request_id="req-1",
            row_id="row-1",
            assignment_unit_id="unit-other",
            assignment=assignment,
            input_fingerprint="1" * 64,
            prediction=0,
            probability_yes=0.25,
            latency_ms=3.0,
        )
    with pytest.raises(RequestConflictError):
        store.save_prediction(
            config=cfg,
            request_id="req-2",
            row_id="row-1",
            assignment_unit_id="unit-100",
            assignment=assignment,
            input_fingerprint="3" * 64,
            prediction=0,
            probability_yes=0.25,
            latency_ms=3.0,
        )


def test_store_concurrent_idempotent_writes(tmp_path: Path) -> None:
    store = ABStore(tmp_path / "concurrent.sqlite3")
    cfg = _make_config(experiment_id="concurrent-exp")
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")
    assignment = assign_group(cfg, "unit-concurrent")

    def _worker(_: int) -> tuple[int, float, bool]:
        rec, reused = store.save_prediction(
            config=cfg,
            request_id="req-same",
            row_id="row-same",
            assignment_unit_id="unit-concurrent",
            assignment=assignment,
            input_fingerprint="f" * 64,
            prediction=0,
            probability_yes=0.125,
            latency_ms=2.0,
        )
        return rec.prediction, rec.probability_yes, reused

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(4)))

    assert len(results) == 4
    assert sum(1 for _, _, reused in results if not reused) == 1
    assert sum(1 for _, _, reused in results if reused) == 3
    assert store.stats(cfg.experiment_id)["successful_predictions"] == 1


def test_store_export_separates_experiments_and_surfaces_write_error(tmp_path: Path) -> None:
    db_path = tmp_path / "multi.sqlite3"
    store = ABStore(db_path)
    cfg_a = _make_config(experiment_id="exp-alpha", weight_a=50, weight_b=50)
    cfg_b = _make_config(experiment_id="exp-beta", weight_a=70, weight_b=30)
    for cfg in (cfg_a, cfg_b):
        store.create_experiment(cfg)
        store.set_status(cfg.experiment_id, "active")
        assignment = assign_group(cfg, "unit-x")
        store.save_prediction(
            config=cfg,
            request_id=f"req-{cfg.experiment_id}",
            row_id="row-shared",
            assignment_unit_id="unit-x",
            assignment=assignment,
            input_fingerprint="a" * 64,
            prediction=0,
            probability_yes=0.2,
            latency_ms=1.5,
        )

    out_a = tmp_path / "export_a"
    out_b = tmp_path / "export_b"
    summary_a1 = store.export_experiment("exp-alpha", out_a)
    csv_first = (out_a / "prediction_log.csv").read_bytes()
    summary_a2 = store.export_experiment("exp-alpha", out_a)
    csv_second = (out_a / "prediction_log.csv").read_bytes()
    summary_b = store.export_experiment("exp-beta", out_b)

    assert csv_first == csv_second
    assert summary_a1["files"]["prediction_log.csv"] == summary_a2["files"]["prediction_log.csv"]
    assert summary_a1["exported_rows"] == 1
    assert summary_b["exported_rows"] == 1
    assert b"exp-beta" not in csv_first
    assert b"exp-alpha" not in (out_b / "prediction_log.csv").read_bytes()

    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE predictions")
    with pytest.raises(StoreError):
        store.stats("exp-alpha")


def test_store_row_id_conflict_concurrent_mismatch_and_joined_export(tmp_path: Path) -> None:
    store = ABStore(tmp_path / "rowid_checks.sqlite3")
    cfg = _make_config(experiment_id="rowid-exp")
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")
    assignment = assign_group(cfg, "unit-r1")

    features: dict[str, object] = {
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
    input_fp = fingerprint({col: features[col] for col in FEATURE_COLUMNS})

    saved, reused = store.save_prediction(
        config=cfg,
        request_id="req-fixed",
        row_id="row-orig",
        assignment_unit_id="unit-r1",
        assignment=assignment,
        input_fingerprint=input_fp,
        prediction=0,
        probability_yes=0.3,
        latency_ms=1.2,
    )
    assert not reused
    assert saved.row_id == "row-orig"

    # Обычный повтор с изменённым row_id отклонён и в lookup_prediction, и в save_prediction.
    with pytest.raises(RequestConflictError):
        store.lookup_prediction(
            cfg.experiment_id, "req-fixed", "unit-r1", input_fp, row_id="row-other"
        )
    with pytest.raises(RequestConflictError):
        store.save_prediction(
            config=cfg,
            request_id="req-fixed",
            row_id="row-other",
            assignment_unit_id="unit-r1",
            assignment=assignment,
            input_fingerprint=input_fp,
            prediction=0,
            probability_yes=0.3,
            latency_ms=1.0,
        )

    # Конкурентный повтор с тем же request_id, но другими row_id (row-orig vs row-alt-*).
    def _concurrent_call(idx: int) -> str:
        candidate_row = "row-orig" if idx == 0 else f"row-alt-{idx}"
        try:
            store.save_prediction(
                config=cfg,
                request_id="req-fixed",
                row_id=candidate_row,
                assignment_unit_id="unit-r1",
                assignment=assignment,
                input_fingerprint=input_fp,
                prediction=0,
                probability_yes=0.3,
                latency_ms=1.0,
            )
            return "ok"
        except RequestConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(_concurrent_call, range(4)))
    assert outcomes == ["ok", "conflict", "conflict", "conflict"]

    # Объединённый экспорт с 15 признаками и проверкой input_fingerprint.
    joined_path = tmp_path / "joined_inputs.csv"
    exported = store.export_joined_inputs(cfg.experiment_id, {"row-orig": features}, joined_path)
    assert exported["rows"] == 1
    assert joined_path.exists()
    header = joined_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    for col in FEATURE_COLUMNS:
        assert col in header
    assert "y" not in header

    with pytest.raises(StoreError):
        store.export_joined_inputs(
            cfg.experiment_id, {"row-orig": {**features, "age": 99}}, joined_path
        )
