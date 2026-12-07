"""Тесты протокола, проверки целостности holdout, HTTP replay и изоляции evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.ab_assignment import assign_group
from src.ab_evaluation import (
    EvaluationError,
    EvaluationProtocol,
    _check_logged_prediction,
    deterministic_request_id,
    features_map_from_frame,
    load_and_verify_holdout_features,
    load_and_verify_holdout_labels,
    load_evaluation_protocol,
    verify_closed_journal_and_join,
    verify_experiment_against_protocol,
)
from src.ab_release import HISTORICAL_PROTOCOL_SHA256
from src.ab_replay import _validate_predict_response
from src.ab_store import ABStore, PredictionRecord
from src.config import SCHEMA_VERSION
from src.download_data import sha256, write_atomic
from src.integrity import fingerprint
from src.manage_ab import main as manage_ab_main
from src.metrics import POSITIVE_CLASS
from src.registry import MODEL_NAME
from src.schema import FEATURE_COLUMNS, feature_group_ids


@pytest.fixture
def sqlite_prediction() -> PredictionRecord:
    return PredictionRecord(
        experiment_id="evaluation",
        request_id="request",
        row_id="row",
        assignment_unit_id="unit",
        assignment_bucket=123,
        assigned_group="A",
        model_name=MODEL_NAME,
        model_version="1",
        model_run_id="source-run",
        model_sha256="a" * 64,
        configuration_fingerprint="b" * 64,
        input_fingerprint="c" * 64,
        prediction=1,
        probability_yes=0.75,
        threshold=0.5,
        created_at_utc="2026-12-07T00:00:00Z",
        latency_ms=1.0,
        status="completed",
    )


@pytest.mark.parametrize(
    ("field", "tampered"),
    [
        ("row_id", "other-row"),
        ("request_id", "other-request"),
        ("assignment_unit_id", "other-unit"),
        ("assignment_bucket", "456"),
        ("assigned_group", "B"),
        ("model_name", "other-model"),
        ("model_version", "2"),
        ("model_run_id", "other-run"),
        ("model_sha256", "d" * 64),
        ("configuration_fingerprint", "d" * 64),
        ("input_fingerprint", "d" * 64),
        ("prediction", "0"),
        ("probability_yes", "0.8"),
        ("probability_yes", "NaN"),
        ("probability_yes", "inf"),
        ("threshold", "0.6"),
        ("status", "failed"),
    ],
)
def test_journal_rejects_prediction_field_mismatch(
    sqlite_prediction: PredictionRecord, field: str, tampered: str
) -> None:
    exported = {key: str(value) for key, value in asdict(sqlite_prediction).items()}
    exported[field] = tampered
    with pytest.raises(EvaluationError, match=f"SQLite prediction mismatch.*{field}"):
        _check_logged_prediction(exported, sqlite_prediction)


def test_journal_accepts_float_round_trip_noise(sqlite_prediction: PredictionRecord) -> None:
    exported = {key: str(value) for key, value in asdict(sqlite_prediction).items()}
    exported.update(probability_yes="0.7500000000000001", threshold="0.49999999999999994")
    _check_logged_prediction(exported, sqlite_prediction)


def _base_feature_row(idx: int) -> dict[str, object]:
    jobs = ("management", "technician", "admin.", "blue-collar")
    months = ("may", "jun", "jul", "nov")
    return {
        "age": 28 + (idx % 30),
        "job": jobs[idx % len(jobs)],
        "marital": "single" if idx % 2 == 0 else "married",
        "education": "tertiary",
        "default": "no",
        "balance": 100 + idx * 17,
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "day": 1 + (idx % 28),
        "month": months[idx % len(months)],
        "campaign": 1 + (idx % 4),
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    }


def _synthetic_holdout_pair(tmp_path: Path, n_rows: int = 24) -> tuple[Path, Path, dict[str, Any]]:
    rows = []
    for idx in range(n_rows):
        feat = _base_feature_row(idx)
        rows.append(feat)
    feat_df = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    group_series = feature_group_ids(feat_df)
    full_feat = feat_df.copy()
    full_feat.insert(0, "feature_group_id", group_series.astype(str))
    full_feat.insert(0, "row_id", [f"syn-row-{i:04d}" for i in range(n_rows)])

    feat_path = tmp_path / "syn_features.csv"
    feat_bytes = full_feat.to_csv(index=False, lineterminator="\n").encode("utf-8")
    write_atomic(feat_path, feat_bytes)

    y_vals = ["yes" if i % 4 == 0 else "no" for i in range(n_rows)]
    n_yes = sum(1 for y in y_vals if y == "yes")
    n_no = n_rows - n_yes
    labels_df = pd.DataFrame({"row_id": full_feat["row_id"], "y": y_vals})
    labels_path = tmp_path / "syn_labels.csv"
    labels_bytes = labels_df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    write_atomic(labels_path, labels_bytes)

    proto_doc: dict[str, Any] = {
        "protocol_version": 1,
        "protocol_status": "approved_pre_holdout",
        "experiment_id": "syn-eval-50-50",
        "experiment_type": "evaluation",
        "model_name": MODEL_NAME,
        "production_version": "1",
        "candidate_version": "2",
        "production_run_id": "a" * 32,
        "candidate_run_id": "b" * 32,
        "production_sha256": "c" * 64,
        "candidate_sha256": "d" * 64,
        "data_fingerprint": "e" * 64,
        "training_fingerprint": "f" * 64,
        "schema_version": SCHEMA_VERSION,
        "sample_size": n_rows,
        "expected_class_counts": {"no": n_no, "yes": n_yes},
        "holdout_manifest": {
            "ab_test_features_path": str(feat_path.relative_to(tmp_path)),
            "ab_test_features_sha256": sha256(feat_bytes),
            "ab_test_labels_path": str(labels_path.relative_to(tmp_path)),
            "ab_test_labels_sha256": sha256(labels_bytes),
        },
        "traffic_weight_a": 50,
        "traffic_weight_b": 50,
        "assignment_seed": 42,
        "assignment_algorithm": "sha256_mod_10000",
        "assignment_unit": "feature_group_id",
        "observation_unit": "row_id",
        "positive_class": POSITIVE_CLASS,
        "threshold_a": 0.5,
        "threshold_b": 0.5,
        "primary_metric": "f1",
        "fixed_horizon": True,
        "early_stopping_allowed": False,
        "alpha": 0.05,
        "min_observed_f1_improvement": 0.02,
        "max_observed_roc_auc_loss": 0.02,
        "confidence_level": 0.95,
        "bootstrap_repetitions": 200,
        "permutation_repetitions": 200,
        "statistical_random_seed": 42,
        "srm_alpha": 0.001,
        "required_prediction_coverage": 1.0,
        "required_label_coverage": 1.0,
        "statistical_algorithm_version": "1.0.0",
        "db_path": "eval.sqlite3",
        "mlflow_experiment": "syn-ab-eval",
    }
    return feat_path, labels_path, proto_doc


def test_repo_protocol_loads_and_matches_manifest_without_opening_holdout() -> None:
    root = Path(__file__).resolve().parents[1]
    protocol = load_evaluation_protocol(root)
    assert protocol.experiment_id == "ab-eval-stage9-50-50"
    assert protocol.experiment_type == "evaluation"
    assert protocol.sample_size == 6785
    assert protocol.expected_no_count == 5920
    assert protocol.expected_yes_count == 865
    assert protocol.bootstrap_repetitions == 10_000
    assert protocol.permutation_repetitions == 10_000

    assert protocol.file_sha256 == HISTORICAL_PROTOCOL_SHA256
    manifest_path = root / "data/processed/bank-marketing/split_manifest.json"
    if manifest_path.is_file():
        files = json.loads(manifest_path.read_bytes())["files"]
        assert (
            protocol.ab_test_features_sha256
            == files["data/holdout/bank-marketing/ab_test_features.csv"]["sha256"]
        )
        assert (
            protocol.ab_test_labels_sha256
            == files["data/holdout/bank-marketing/ab_test_labels.csv"]["sha256"]
        )


def test_protocol_rejects_modified_parameters(tmp_path: Path) -> None:
    _, _, base_doc = _synthetic_holdout_pair(tmp_path)
    for field, bad_val in (
        ("protocol_status", "draft"),
        ("early_stopping_allowed", True),
        ("fixed_horizon", False),
        ("traffic_weight_a", 60),
        ("primary_metric", "accuracy"),
    ):
        bad = {**base_doc, field: bad_val}
        p = tmp_path / f"bad_{field}.json"
        write_atomic(p, json.dumps(bad).encode("utf-8"))
        with pytest.raises(EvaluationError):
            load_evaluation_protocol(tmp_path, p)


def test_holdout_verification_replay_resume_and_one_to_one_join(tmp_path: Path) -> None:
    feat_path, labels_path, doc = _synthetic_holdout_pair(tmp_path, n_rows=20)
    proto_path = tmp_path / "proto.json"
    write_atomic(proto_path, json.dumps(doc).encode("utf-8"))
    protocol: EvaluationProtocol = load_evaluation_protocol(tmp_path, proto_path)

    features_df = load_and_verify_holdout_features(
        tmp_path, protocol, features_path=feat_path, verify_manifest=False
    )
    assert len(features_df) == 20
    assert "y" not in features_df.columns
    assert "duration" not in features_df.columns

    store = ABStore(protocol.db_path)
    cfg = protocol.to_experiment_config()
    store.create_experiment(cfg)
    verify_experiment_against_protocol(store.get_experiment(cfg.experiment_id), protocol)
    store.set_status(cfg.experiment_id, "active")

    # Имитируем прерванный replay: первые 8 строк сохранены, затем возобновляем с оставшихся 12.
    feat_map = features_map_from_frame(features_df)
    rows_meta = [
        (str(r["row_id"]), str(r["feature_group_id"]))
        for r in features_df[["row_id", "feature_group_id"]].to_dict(orient="records")
    ]
    for idx, (row_id, unit_id) in enumerate(rows_meta):
        req_id = deterministic_request_id(cfg.experiment_id, row_id)
        assign = assign_group(cfg, unit_id)
        prob = 0.7 if (idx % 4 == 0 and assign.group == "B") else 0.2
        pred = 1 if prob >= 0.5 else 0
        resp_body = {
            "experiment_id": cfg.experiment_id,
            "request_id": req_id,
            "group": assign.group,
            "model_version": assign.model_version,
            "config_fingerprint": cfg.config_fingerprint,
            "threshold": 0.5,
            "probability_yes": prob,
            "prediction": pred,
        }
        _validate_predict_response(
            status=200,
            body=resp_body,
            config=cfg,
            request_id=req_id,
            assignment_unit_id=unit_id,
        )
        store.save_prediction(
            config=cfg,
            request_id=req_id,
            row_id=row_id,
            assignment_unit_id=unit_id,
            assignment=assign,
            input_fingerprint=fingerprint(feat_map[row_id]),
            prediction=pred,
            probability_yes=prob,
            latency_ms=1.5,
        )
        if idx == 7:
            assert len(store.existing_row_ids(cfg.experiment_id)) == 8

    assert len(store.existing_row_ids(cfg.experiment_id)) == 20
    store.set_status(cfg.experiment_id, "closed")
    out_dir = tmp_path / "exported"
    store.export_experiment(cfg.experiment_id, out_dir)
    labels_df = load_and_verify_holdout_labels(
        tmp_path,
        protocol,
        set(features_df["row_id"].astype(str)),
        labels_path=labels_path,
        verify_manifest=False,
    )
    merged, integrity = verify_closed_journal_and_join(
        snapshot=store.closed_snapshot(protocol.experiment_id),
        protocol=protocol,
        features_df=features_df,
        labels_df=labels_df,
        prediction_log_path=out_dir / "prediction_log.csv",
    )
    assert integrity["prediction_coverage"] == 1.0
    assert integrity["label_coverage"] == 1.0
    assert len(merged) == 20

    # Проверка отказа при отсутствии/дублировании метки
    bad_labels = tmp_path / "bad_labels.csv"
    bad_df = labels_df.iloc[:-1]
    bad_df.to_csv(bad_labels, index=False)
    with pytest.raises(EvaluationError):
        load_and_verify_holdout_labels(
            tmp_path,
            protocol,
            set(features_df["row_id"].astype(str)),
            labels_path=bad_labels,
            verify_manifest=False,
        )


def test_create_evaluation_blocks_mixing_demonstration_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, doc = _synthetic_holdout_pair(tmp_path)
    proto_path = tmp_path / "proto.json"
    write_atomic(proto_path, json.dumps(doc).encode("utf-8"))
    store = ABStore(tmp_path / "eval.sqlite3")
    demo_cfg = load_evaluation_protocol(tmp_path, proto_path).to_experiment_config()
    from src.ab_config import build_experiment_config

    mixed = build_experiment_config(
        experiment_id="demo-in-eval-db",
        experiment_type="demonstration",
        model_name=demo_cfg.model_name,
        production_version="1",
        candidate_version="2",
        production_run_id=demo_cfg.production_run_id,
        candidate_run_id=demo_cfg.candidate_run_id,
        production_sha256=demo_cfg.production_sha256,
        candidate_sha256=demo_cfg.candidate_sha256,
        data_fingerprint=demo_cfg.data_fingerprint,
        training_fingerprint=demo_cfg.training_fingerprint,
    )
    store.create_experiment(mixed)

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    code = manage_ab_main(
        [
            "--root",
            str(root),
            "--db-path",
            str(tmp_path / "eval.sqlite3"),
            "create-evaluation",
            "--protocol",
            str(proto_path),
        ]
    )
    assert code == 1
