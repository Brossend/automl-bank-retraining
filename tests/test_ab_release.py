"""Тесты критериев выпуска, ArtifactReleaseVerifier и RegistryLifecycle на фикстурах."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import mlflow.tracking._model_registry.utils as mr_utils
import mlflow.tracking._tracking_service.utils as ts_utils
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.ab_api import create_app
from src.ab_assignment import assign_group
from src.ab_config import RouterSettings
from src.ab_evaluation import (
    EvaluationProtocol,
    deterministic_request_id,
    load_evaluation_protocol,
)
from src.ab_release import (
    ArtifactReleaseVerifier,
    apply_release_decision,
    evaluate_promotion_criteria,
    run_offline_evaluation_analysis,
)
from src.ab_store import ABStore
from src.baseline import build_pipeline, feature_frame
from src.config import SCHEMA_VERSION
from src.data import prepare_records
from src.download_data import sha256, write_atomic
from src.integrity import fingerprint
from src.metrics import POSITIVE_CLASS
from src.prepare_data import json_bytes
from src.registry import (
    ALIAS,
    ARCHIVED,
    CHALLENGER,
    MODEL_NAME,
    PRODUCTION,
    STAGING,
    RegistryError,
    aliases_for,
    tracking_checksum,
    versions_for,
)
from src.schema import FEATURE_COLUMNS, NUMERIC_RANGES, feature_group_ids, read_raw_csv

DATA_FP = "e9a65db7fbf2a6abc672cd8a870c8e8f4940ff0fa1c33a63df8f6b9810f490f2"


@pytest.fixture(autouse=True)
def _reset_mlflow_global_uris() -> Iterator[None]:
    prev_tracking = ts_utils._tracking_uri
    prev_registry = mr_utils._registry_uri
    try:
        yield
    finally:
        ts_utils._tracking_uri = prev_tracking
        mr_utils._registry_uri = prev_registry


def _dummy_protocol(tmp_path: Path, **overrides: Any) -> tuple[EvaluationProtocol, Path]:
    feat_path = tmp_path / "f.csv"
    lbl_path = tmp_path / "l.csv"
    if not feat_path.exists():
        write_atomic(feat_path, b"dummy")
    if not lbl_path.exists():
        write_atomic(lbl_path, b"dummy")
    doc: dict[str, Any] = {
        "protocol_version": 1,
        "protocol_status": "approved_pre_holdout",
        "experiment_id": "rel-test-exp",
        "experiment_type": "evaluation",
        "model_name": MODEL_NAME,
        "production_version": "1",
        "candidate_version": "2",
        "production_run_id": "a" * 32,
        "candidate_run_id": "b" * 32,
        "production_sha256": "c" * 64,
        "candidate_sha256": "d" * 64,
        "data_fingerprint": DATA_FP,
        "training_fingerprint": "f" * 64,
        "schema_version": SCHEMA_VERSION,
        "sample_size": 100,
        "expected_class_counts": {"no": 80, "yes": 20},
        "holdout_manifest": {
            "ab_test_features_path": "f.csv",
            "ab_test_features_sha256": sha256(b"dummy"),
            "ab_test_labels_path": "l.csv",
            "ab_test_labels_sha256": sha256(b"dummy"),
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
        "bootstrap_repetitions": 500,
        "permutation_repetitions": 500,
        "statistical_random_seed": 42,
        "srm_alpha": 0.001,
        "required_prediction_coverage": 1.0,
        "required_label_coverage": 1.0,
        "statistical_algorithm_version": "1.0.0",
        "db_path": "eval.sqlite3",
        "mlflow_experiment": "rel-mlflow",
    }
    doc.update(overrides)
    proto_path = tmp_path / "proto.json"
    write_atomic(proto_path, json.dumps(doc).encode("utf-8"))
    return load_evaluation_protocol(tmp_path, proto_path), proto_path


def test_promotion_criteria_blocks_and_outcomes(tmp_path: Path) -> None:
    proto, _ = _dummy_protocol(tmp_path)
    ok_int = {
        "all_checks_passed": True,
        "prediction_coverage": 1.0,
        "label_coverage": 1.0,
        "unresolved_failures": 0,
    }
    ok_tr = {"disjoint_assignment_units": True}
    ok_srm = {"srm_detected": False, "p_value": 0.8}

    # 1. Полный проход -> promote
    dec_ok = evaluate_promotion_criteria(
        protocol=proto,
        integrity=ok_int,
        traffic=ok_tr,
        srm=ok_srm,
        metrics_summary={
            "model_a": {"f1": 0.42, "roc_auc": 0.76},
            "model_b": {"f1": 0.47, "roc_auc": 0.80},
            "delta_f1": 0.05,
            "delta_roc_auc": 0.04,
        },
        perm_result={"p_value": 0.01},
        boot_result={"ci_low": 0.01, "ci_high": 0.09},
    )
    assert dec_ok["verdict"] == "promote"

    # 2. Недостаточная значимость / CI <= 0 -> inconclusive
    dec_inc = evaluate_promotion_criteria(
        protocol=proto,
        integrity=ok_int,
        traffic=ok_tr,
        srm=ok_srm,
        metrics_summary={
            "model_a": {"f1": 0.42, "roc_auc": 0.76},
            "model_b": {"f1": 0.45, "roc_auc": 0.79},
            "delta_f1": 0.03,
            "delta_roc_auc": 0.03,
        },
        perm_result={"p_value": 0.20},
        boot_result={"ci_low": -0.02, "ci_high": 0.08},
    )
    assert dec_inc["verdict"] == "inconclusive"
    assert dec_inc["promote_allowed"] is False

    # 3. Недостаточный прирост F1 / ухудшение ROC-AUC -> retain_production
    dec_ret = evaluate_promotion_criteria(
        protocol=proto,
        integrity=ok_int,
        traffic=ok_tr,
        srm=ok_srm,
        metrics_summary={
            "model_a": {"f1": 0.45, "roc_auc": 0.80},
            "model_b": {"f1": 0.44, "roc_auc": 0.75},
            "delta_f1": -0.01,
            "delta_roc_auc": -0.05,
        },
        perm_result={"p_value": 0.40},
        boot_result={"ci_low": -0.05, "ci_high": 0.03},
    )
    assert dec_ret["verdict"] == "retain_production"

    # 4. Неполные данные -> invalid
    dec_inv = evaluate_promotion_criteria(
        protocol=proto,
        integrity={**ok_int, "prediction_coverage": 0.99},
        traffic=ok_tr,
        srm=ok_srm,
        metrics_summary={
            "model_a": {"f1": 0.42, "roc_auc": 0.76},
            "model_b": {"f1": 0.47, "roc_auc": 0.80},
            "delta_f1": 0.05,
            "delta_roc_auc": 0.04,
        },
        perm_result={"p_value": 0.01},
        boot_result={"ci_low": 0.01, "ci_high": 0.09},
    )
    assert dec_inv["verdict"] == "invalid"


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="Run isolated promotion test in WSL or Linux")
def test_isolated_release_verifier_promote_and_tamper_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tracking_server: str,
    raw_csv: bytes,
) -> None:
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_server)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", tracking_server)
    mlflow.set_tracking_uri(tracking_server)
    mlflow.set_registry_uri(tracking_server)
    client = MlflowClient(tracking_uri=tracking_server, registry_uri=tracking_server)

    validation, _ = prepare_records(read_raw_csv(raw_csv), DATA_FP)
    features = feature_frame(validation)
    pipe_a = build_pipeline({"n_estimators": 4, "random_state": 42, "n_jobs": 1})
    pipe_b = build_pipeline({"n_estimators": 4, "random_state": 42, "n_jobs": 1})
    pipe_b.set_params(
        classifier=LGBMClassifier(n_estimators=4, random_state=42, n_jobs=1, verbosity=-1)
    )
    pipe_a.fit(features, validation["y"])
    pipe_b.fit(features, validation["y"])

    exp_id = client.create_experiment("iso-release")
    client.create_registered_model(MODEL_NAME)
    with mlflow.start_run(experiment_id=exp_id) as run_a:
        mlflow.sklearn.log_model(
            pipe_a,
            "model",
            signature=infer_signature(features, pipe_a.predict(features)),
            pip_requirements=[],
        )
        run_a_id = run_a.info.run_id
    src_a = client.get_run(run_a_id).info.artifact_uri.rstrip("/") + "/model"
    mv_a = client.create_model_version(
        MODEL_NAME,
        src_a,
        run_id=run_a_id,
        tags={
            "dataset": "bank-marketing",
            "data_fingerprint": DATA_FP,
            "schema_version": SCHEMA_VERSION,
            "positive_class": "1",
            "threshold": "0.5",
            "source_run_id": run_a_id,
        },
    )
    client.transition_model_version_stage(MODEL_NAME, mv_a.version, PRODUCTION)
    client.set_registered_model_alias(MODEL_NAME, ALIAS, mv_a.version)
    sha_a = tracking_checksum(f"models:/{MODEL_NAME}/{mv_a.version}/model.pkl")

    with mlflow.start_run(experiment_id=exp_id) as run_b:
        mlflow.sklearn.log_model(
            pipe_b,
            "serving_model",
            signature=infer_signature(features, pipe_b.predict(features)),
            pip_requirements=[],
        )
        run_b_id = run_b.info.run_id
    src_b = client.get_run(run_b_id).info.artifact_uri.rstrip("/") + "/serving_model"
    sha_b = tracking_checksum(f"runs:/{run_b_id}/serving_model/model.pkl")
    train_fp = "f" * 64
    mv_b = client.create_model_version(
        MODEL_NAME,
        src_b,
        run_id=run_b_id,
        tags={
            "dataset": "bank-marketing",
            "data_fingerprint": DATA_FP,
            "schema_version": SCHEMA_VERSION,
            "positive_class": "1",
            "threshold": "0.5",
            "source_run_id": run_b_id,
            "model_role": "candidate",
            "model_sha256": sha_b,
            "training_fingerprint": train_fp,
            "eligible_for_staging": "true",
            "baseline_version": str(mv_a.version),
            "baseline_run_id": run_a_id,
        },
    )
    client.transition_model_version_stage(MODEL_NAME, mv_b.version, STAGING)
    client.set_registered_model_alias(MODEL_NAME, CHALLENGER, mv_b.version)

    # Синтетическая выборка с чётким преимуществом модели B
    n_rows = 120
    sub_feats = features.iloc[:n_rows].copy().reset_index(drop=True)
    sub_feats["balance"] = [int(sub_feats.loc[i, "balance"]) + i for i in range(n_rows)]
    groups = feature_group_ids(sub_feats)
    sub_feats.insert(0, "feature_group_id", groups.astype(str))
    sub_feats.insert(0, "row_id", [f"row-rel-{i:04d}" for i in range(n_rows)])
    feat_path = tmp_path / "f.csv"
    write_atomic(feat_path, sub_feats.to_csv(index=False, lineterminator="\n").encode("utf-8"))

    # Задаём y так, чтобы предсказания B были точными, а A — нет
    y_vals = [1 if i % 4 == 0 else 0 for i in range(n_rows)]
    lbl_df = pd.DataFrame({"row_id": sub_feats["row_id"], "y": y_vals})
    lbl_path = tmp_path / "l.csv"
    write_atomic(lbl_path, lbl_df.to_csv(index=False, lineterminator="\n").encode("utf-8"))

    proto, proto_path = _dummy_protocol(
        tmp_path,
        production_version=str(mv_a.version),
        candidate_version=str(mv_b.version),
        production_run_id=run_a_id,
        candidate_run_id=run_b_id,
        production_sha256=sha_a,
        candidate_sha256=sha_b,
        training_fingerprint=train_fp,
        sample_size=n_rows,
        expected_class_counts={"no": n_rows - sum(y_vals), "yes": sum(y_vals)},
        holdout_manifest={
            "ab_test_features_path": "f.csv",
            "ab_test_features_sha256": sha256(feat_path.read_bytes()),
            "ab_test_labels_path": "l.csv",
            "ab_test_labels_sha256": sha256(lbl_path.read_bytes()),
        },
        bootstrap_repetitions=300,
        permutation_repetitions=300,
    )

    store = ABStore(proto.db_path)
    cfg = proto.to_experiment_config()
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")

    for i, row in enumerate(sub_feats.to_dict(orient="records")):
        rid = str(row["row_id"])
        gid = str(row["feature_group_id"])
        req_id = deterministic_request_id(cfg.experiment_id, rid)
        assign = assign_group(cfg, gid)
        y_true = y_vals[i]
        # B предсказывает почти идеально, A — с ошибками
        prob = (
            (0.88 if y_true == 1 else 0.10)
            if assign.group == "B"
            else (0.35 if y_true == 1 else 0.65)
        )
        pred = 1 if prob >= 0.5 else 0
        canonical = {col: row[col] for col in FEATURE_COLUMNS}
        store.save_prediction(
            config=cfg,
            request_id=req_id,
            row_id=rid,
            assignment_unit_id=gid,
            assignment=assign,
            input_fingerprint=fingerprint(canonical),
            prediction=pred,
            probability_yes=prob,
            latency_ms=1.0,
        )
    store.set_status(cfg.experiment_id, "closed")

    evidence_dir = tmp_path / "evidence"
    figures_dir = tmp_path / "figures"
    analysis = run_offline_evaluation_analysis(
        root=tmp_path,
        protocol=proto,
        store=store,
        evidence_dir=evidence_dir,
        figures_dir=figures_dir,
        features_path=feat_path,
        labels_path=lbl_path,
        verify_manifest=False,
    )
    decision = analysis["release_decision"]
    assert decision["verdict"] == "promote"

    # Все негативные проверки подмены доказательств (включая пересчёт evidence_manifest)
    from src.ab_config import build_release_binding

    tampered_verifier = ArtifactReleaseVerifier(
        evidence_dir=evidence_dir,
        protocol_path=proto_path,
        root=tmp_path,
        store=store,
        client=client,
        expected_protocol_sha256=proto.file_sha256,
        features_path=feat_path,
        labels_path=lbl_path,
        verify_manifest=False,
        recompute_stats=True,
    )
    bad_binding = build_release_binding(
        cfg,
        experiment_data_sha256=proto.ab_test_features_sha256,
        experiment_config_sha256=sha256((evidence_dir / "experiment_config.json").read_bytes()),
    )

    def _update_manifest_hash(name: str, data: bytes) -> None:
        mf_path = evidence_dir / "evidence_manifest.json"
        mf_doc = json.loads(mf_path.read_bytes())
        mf_doc["artifacts_sha256"][name] = sha256(data)
        write_atomic(mf_path, json.dumps(mf_doc).encode("utf-8"))

    # Запрет recompute_stats=False при promotion
    disabled_verifier = ArtifactReleaseVerifier(
        evidence_dir=evidence_dir,
        protocol_path=proto_path,
        root=tmp_path,
        store=store,
        client=client,
        expected_protocol_sha256=proto.file_sha256,
        features_path=feat_path,
        labels_path=lbl_path,
        verify_manifest=False,
        recompute_stats=False,
    )
    with pytest.raises(RegistryError):
        disabled_verifier.verify(decision["decision_id"], bad_binding)

    orig_manifest = (evidence_dir / "evidence_manifest.json").read_bytes()
    orig_joined = (evidence_dir / "joined_evaluation.csv").read_bytes()
    orig_log = (evidence_dir / "prediction_log.csv").read_bytes()
    orig_dec = (evidence_dir / "release_decision.json").read_bytes()
    orig_cfg = (evidence_dir / "experiment_config.json").read_bytes()
    orig_proto = proto_path.read_bytes()

    verifier_options: dict[str, Any] = {
        "evidence_dir": evidence_dir,
        "protocol_path": proto_path,
        "root": tmp_path,
        "store": store,
        "features_path": feat_path,
        "labels_path": lbl_path,
        "verify_manifest": False,
    }
    no_anchor = ArtifactReleaseVerifier(**verifier_options, client=client)
    with pytest.raises(RegistryError, match="trusted protocol SHA-256 anchor"):
        no_anchor.verify(decision["decision_id"], bad_binding)
    offline = ArtifactReleaseVerifier(
        **verifier_options, expected_protocol_sha256=proto.file_sha256
    )
    with pytest.raises(RegistryError, match="live MLflow Registry client"):
        offline.verify(decision["decision_id"], bad_binding)
    offline_audit = offline.audit(decision["decision_id"], bad_binding)
    assert offline_audit["audit_passed"]
    assert offline_audit["recomputed_verdict"] == "promote"
    assert not offline_audit["promote_allowed"]
    assert not offline_audit["registry_verified"]
    untrusted_db_verifier = ArtifactReleaseVerifier(
        **{**verifier_options, "store": ABStore(tmp_path / "unpinned.sqlite3")},
        client=client,
        expected_protocol_sha256=proto.file_sha256,
    )
    with pytest.raises(RegistryError, match="SQLite store pinned"):
        untrusted_db_verifier.verify(decision["decision_id"], bad_binding)

    def registry_unavailable(*args: Any, **kwargs: Any) -> None:
        raise RegistryError("Registry verification unavailable")

    with monkeypatch.context() as fault:
        fault.setattr("src.ab_release.validate_model_version", registry_unavailable)
        with pytest.raises(RegistryError, match="Registry verification unavailable"):
            tampered_verifier.verify(decision["decision_id"], bad_binding)

    # Подмена обоих журналов сохраняет строки, маршрутизацию и правило порога.
    log_path = evidence_dir / "prediction_log.csv"
    joined_path = evidence_dir / "joined_evaluation.csv"
    log = pd.read_csv(log_path, dtype=str, keep_default_na=False)
    joined = pd.read_csv(joined_path, dtype=str, keep_default_na=False)
    row_id = log.at[0, "row_id"]
    new_prediction = 1 - int(log.at[0, "prediction"])
    new_probability = "0.99" if new_prediction else "0.01"
    for path, frame in ((log_path, log), (joined_path, joined)):
        match = frame["row_id"] == row_id
        frame.loc[match, "prediction"] = str(new_prediction)
        frame.loc[match, "probability_yes"] = new_probability
        write_atomic(path, frame.to_csv(index=False, lineterminator="\n").encode())
    integrity_path = evidence_dir / "integrity_checks.json"
    original_integrity = integrity_path.read_bytes()
    forged_integrity = json.loads(original_integrity)
    forged_integrity["prediction_log_sha256"] = sha256(log_path.read_bytes())
    write_atomic(integrity_path, json_bytes(forged_integrity))
    for path in (log_path, joined_path, integrity_path):
        _update_manifest_hash(path.name, path.read_bytes())
    with pytest.raises(RegistryError, match="SQLite prediction mismatch.*prediction"):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(log_path, orig_log)
    write_atomic(joined_path, orig_joined)
    write_atomic(integrity_path, original_integrity)
    write_atomic(evidence_dir / "evidence_manifest.json", orig_manifest)

    # 1. Изменение фактических меток y в joined_evaluation.csv + пересчёт manifest
    j_df = pd.read_csv(evidence_dir / "joined_evaluation.csv")
    j_bad_y = j_df.copy()
    j_bad_y.loc[0, "y"] = 1 - int(j_bad_y.loc[0, "y"])
    bad_bytes = j_bad_y.to_csv(index=False, lineterminator="\n").encode("utf-8")
    write_atomic(evidence_dir / "joined_evaluation.csv", bad_bytes)
    _update_manifest_hash("joined_evaluation.csv", bad_bytes)
    with pytest.raises(RegistryError):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(evidence_dir / "joined_evaluation.csv", orig_joined)
    write_atomic(evidence_dir / "evidence_manifest.json", orig_manifest)

    # 2. Изменение probability_yes в joined_evaluation.csv + пересчёт manifest
    j_bad_p = j_df.copy()
    j_bad_p.loc[0, "probability_yes"] = 0.123456
    bad_bytes = j_bad_p.to_csv(index=False, lineterminator="\n").encode("utf-8")
    write_atomic(evidence_dir / "joined_evaluation.csv", bad_bytes)
    _update_manifest_hash("joined_evaluation.csv", bad_bytes)
    with pytest.raises(RegistryError):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(evidence_dir / "joined_evaluation.csv", orig_joined)
    write_atomic(evidence_dir / "evidence_manifest.json", orig_manifest)

    # 3. Подмена групп A/B в joined_evaluation.csv
    j_bad_g = j_df.copy()
    j_bad_g.loc[0, "assigned_group"] = "A" if j_bad_g.loc[0, "assigned_group"] == "B" else "B"
    bad_bytes = j_bad_g.to_csv(index=False, lineterminator="\n").encode("utf-8")
    write_atomic(evidence_dir / "joined_evaluation.csv", bad_bytes)
    _update_manifest_hash("joined_evaluation.csv", bad_bytes)
    with pytest.raises(RegistryError):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(evidence_dir / "joined_evaluation.csv", orig_joined)
    write_atomic(evidence_dir / "evidence_manifest.json", orig_manifest)

    # 4. Изменение row_id в joined_evaluation.csv
    j_bad_id = j_df.copy()
    j_bad_id.loc[0, "row_id"] = "tampered-row-id"
    bad_bytes = j_bad_id.to_csv(index=False, lineterminator="\n").encode("utf-8")
    write_atomic(evidence_dir / "joined_evaluation.csv", bad_bytes)
    _update_manifest_hash("joined_evaluation.csv", bad_bytes)
    with pytest.raises(RegistryError):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(evidence_dir / "joined_evaluation.csv", orig_joined)
    write_atomic(evidence_dir / "evidence_manifest.json", orig_manifest)

    # 5. Подмена исходного протокола относительно доверенного якоря
    tampered_proto = {**json.loads(orig_proto), "alpha": 0.99}
    write_atomic(proto_path, json.dumps(tampered_proto).encode("utf-8"))
    with pytest.raises(RegistryError):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(proto_path, orig_proto)

    # 6. Подмена минимального прироста F1 / порога значимости
    tampered_proto2 = {**json.loads(orig_proto), "min_observed_f1_improvement": 0.001}
    write_atomic(proto_path, json.dumps(tampered_proto2).encode("utf-8"))
    with pytest.raises(RegistryError):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(proto_path, orig_proto)

    # 7. Подмена закрытого журнала prediction_log.csv
    (evidence_dir / "prediction_log.csv").write_bytes(orig_log + b"#tamper\n")
    with pytest.raises(RegistryError):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(evidence_dir / "prediction_log.csv", orig_log)

    # 8. Подмена итогового verdict в release_decision.json
    bad_dec = {**decision, "verdict": "inconclusive", "promote_allowed": False}
    write_atomic(evidence_dir / "release_decision.json", json.dumps(bad_dec).encode("utf-8"))
    with pytest.raises(RegistryError):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(evidence_dir / "release_decision.json", orig_dec)

    # 9. Попытка выпуска по demonstration эксперименту
    bad_cfg = {**json.loads(orig_cfg), "experiment_type": "demonstration"}
    write_atomic(evidence_dir / "experiment_config.json", json.dumps(bad_cfg).encode("utf-8"))
    with pytest.raises(RegistryError):
        tampered_verifier.verify(decision["decision_id"], bad_binding)
    write_atomic(evidence_dir / "experiment_config.json", orig_cfg)

    # Легитимный promote на изолированном tracking_server
    example: dict[str, object] = {
        col: (int(sub_feats.iloc[0][col]) if col in NUMERIC_RANGES else str(sub_feats.iloc[0][col]))
        for col in FEATURE_COLUMNS
    }
    release_options: dict[str, Any] = dict(
        root=tmp_path,
        client=client,
        protocol=proto,
        evidence_dir=evidence_dir,
        protocol_path=proto_path,
        release_decision=decision,
        store=store,
        operation_id="iso-promote-op",
        example_features=example,
        features_path=feat_path,
        labels_path=lbl_path,
        verify_manifest=False,
    )
    with pytest.raises(RegistryError, match="trusted protocol SHA-256 anchor"):
        apply_release_decision(**release_options)
    assert aliases_for(client) == {ALIAS: str(mv_a.version), CHALLENGER: str(mv_b.version)}
    outcome = apply_release_decision(
        **release_options,
        expected_protocol_sha256=proto.file_sha256,
    )
    assert outcome["action"] == "promoted"
    stages = {str(v.version): v.current_stage for v in versions_for(client)}
    aliases = aliases_for(client)
    assert stages[str(mv_b.version)] == PRODUCTION
    assert stages[str(mv_a.version)] == ARCHIVED
    assert aliases[ALIAS] == str(mv_b.version)
    assert CHALLENGER not in aliases

    # Проверка безопасного rollback в изолированном Registry обратно на v1
    from src.registry_lifecycle import RegistryLifecycle

    rb_lifecycle = RegistryLifecycle(tmp_path, client, DATA_FP)
    rb_journal = rb_lifecycle.rollback(
        operation_id="iso-rollback-op",
        current_version=str(mv_b.version),
        promotion_id="iso-promote-op",
        reason="Isolated rollback verification check",
    )
    assert rb_journal["status"] == "completed"
    stages_after_rb = {str(v.version): v.current_stage for v in versions_for(client)}
    aliases_after_rb = aliases_for(client)
    assert stages_after_rb[str(mv_a.version)] == PRODUCTION
    assert stages_after_rb[str(mv_b.version)] == ARCHIVED
    assert aliases_after_rb[ALIAS] == str(mv_a.version)

    # После смены топологии прежний не-evaluation эксперимент не использует тихо новые версии -> 503
    old_settings = RouterSettings(
        host="127.0.0.1",
        port=8000,
        db_path=tmp_path / "old_demo.sqlite3",
        tracking_uri=tracking_server,
        model_name=MODEL_NAME,
        data_fingerprint=DATA_FP,
        schema_version=SCHEMA_VERSION,
        positive_class=POSITIVE_CLASS,
        threshold=0.5,
        assignment_seed=42,
        assignment_algorithm="sha256_mod_10000",
        max_content_length_bytes=65536,
        verify_topology_on_predict=True,
        demo_mlflow_experiment="unused",
        evaluation_protocol_draft={},
    )
    old_store = ABStore(old_settings.db_path)
    from src.ab_config import build_experiment_config

    old_demo = build_experiment_config(
        experiment_id="old-demo-before-promote",
        experiment_type="demonstration",
        model_name=MODEL_NAME,
        production_version=str(mv_a.version),
        candidate_version=str(mv_b.version),
        production_run_id=run_a_id,
        candidate_run_id=run_b_id,
        production_sha256=sha_a,
        candidate_sha256=sha_b,
        data_fingerprint=DATA_FP,
        training_fingerprint=train_fp,
    )
    old_store.create_experiment(old_demo)
    old_store.set_status(old_demo.experiment_id, "active")
    app = create_app(settings=old_settings, preload=False)
    http = app.test_client()
    post_resp = http.post(
        "/predict",
        json={
            "experiment_id": old_demo.experiment_id,
            "request_id": "after-promote-req",
            "assignment_unit_id": "u-after-promote",
            "features": example,
        },
    )
    assert post_resp.status_code == 503
