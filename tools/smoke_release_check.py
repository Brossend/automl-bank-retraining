"""Синтетическая сквозная проверка ArtifactReleaseVerifier, promote и rollback в контейнере."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.ab_assignment import assign_group
from src.ab_config import build_release_binding, load_router_settings
from src.ab_evaluation import deterministic_request_id, load_evaluation_protocol
from src.ab_models import resolve_current_pair
from src.ab_release import (
    ArtifactReleaseVerifier,
    apply_release_decision,
    run_offline_evaluation_analysis,
)
from src.ab_store import ABStore
from src.download_data import sha256, write_atomic
from src.integrity import fingerprint
from src.registry import CHALLENGER, MODEL_NAME, STAGING, RegistryError, aliases_for, versions_for
from src.registry_lifecycle import RegistryLifecycle
from src.schema import FEATURE_COLUMNS


def run_smoke_release_check(*, root: Path, tracking_uri: str) -> dict[str, Any]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    settings = load_router_settings(root)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    pair = resolve_current_pair(client, settings)

    scratch = root / ".runtime/ab/smoke_stage10"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)

    feats_src = root / "data/holdout/bank-marketing/ab_test_features.csv"
    feats = pd.read_csv(feats_src).head(200)
    feats_path = scratch / "smoke_features.csv"
    write_atomic(feats_path, feats.to_csv(index=False, lineterminator="\n").encode("utf-8"))

    # Синтетические метки для временной дымовой проверки: вариант B точен, A инвертирован.
    exp_id = "ab-smoke-eval-stage10"
    eval_db_path = scratch / "smoke_eval.sqlite3"
    labels_rows: list[dict[str, Any]] = []
    for idx in range(len(feats)):
        rid = str(feats.loc[idx, "row_id"])
        labels_rows.append({"row_id": rid, "y": "yes" if idx % 4 == 0 else "no"})
    labels_df = pd.DataFrame(labels_rows)
    labels_path = scratch / "smoke_labels.csv"
    write_atomic(labels_path, labels_df.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    yes_cnt = int((labels_df["y"] == "yes").sum())
    no_cnt = int((labels_df["y"] == "no").sum())

    proto_doc: dict[str, Any] = {
        "protocol_version": 1,
        "protocol_status": "approved_pre_holdout",
        "experiment_id": exp_id,
        "experiment_type": "evaluation",
        "model_name": settings.model_name,
        "production_version": pair["production_version"],
        "candidate_version": pair["candidate_version"],
        "production_run_id": pair["production_run_id"],
        "candidate_run_id": pair["candidate_run_id"],
        "production_sha256": pair["production_sha256"],
        "candidate_sha256": pair["candidate_sha256"],
        "data_fingerprint": settings.data_fingerprint,
        "training_fingerprint": pair["training_fingerprint"],
        "schema_version": settings.schema_version,
        "sample_size": len(feats),
        "expected_class_counts": {"no": no_cnt, "yes": yes_cnt},
        "holdout_manifest": {
            "ab_test_features_path": feats_path.relative_to(root).as_posix(),
            "ab_test_features_sha256": sha256(feats_path.read_bytes()),
            "ab_test_labels_path": labels_path.relative_to(root).as_posix(),
            "ab_test_labels_sha256": sha256(labels_path.read_bytes()),
        },
        "traffic_weight_a": 50,
        "traffic_weight_b": 50,
        "assignment_seed": 42,
        "assignment_algorithm": "sha256_mod_10000",
        "assignment_unit": "feature_group_id",
        "observation_unit": "row_id",
        "positive_class": 1,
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
        "db_path": eval_db_path.relative_to(root).as_posix(),
        "mlflow_experiment": "smoke-ab-eval-stage10",
    }
    proto_path = scratch / "smoke_protocol.json"
    write_atomic(proto_path, json.dumps(proto_doc, indent=2).encode("utf-8"))
    protocol = load_evaluation_protocol(root, proto_path)

    store = ABStore(protocol.db_path)
    cfg = protocol.to_experiment_config()
    store.create_experiment(cfg)
    store.set_status(cfg.experiment_id, "active")

    for idx, row in enumerate(feats.to_dict(orient="records")):
        rid = str(row["row_id"])
        gid = str(row["feature_group_id"])
        req_id = deterministic_request_id(cfg.experiment_id, rid)
        assign = assign_group(cfg, gid)
        y_true = 1 if idx % 4 == 0 else 0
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

    ev_dir = scratch / "evidence"
    fig_dir = scratch / "figures"
    analysis = run_offline_evaluation_analysis(
        root=root,
        protocol=protocol,
        store=store,
        evidence_dir=ev_dir,
        figures_dir=fig_dir,
        features_path=feats_path,
        labels_path=labels_path,
        verify_manifest=False,
    )
    decision = analysis["release_decision"]
    if decision["verdict"] != "promote":
        raise RuntimeError(f"Expected synthetic verdict 'promote', got {decision}")

    # Негативная проверка: подделка joined_evaluation.csv + пересчет evidence_manifest.json
    tamper_dir = scratch / "evidence_tampered"
    shutil.copytree(ev_dir, tamper_dir)
    tampered_csv = tamper_dir / "joined_evaluation.csv"
    tdf = pd.read_csv(tampered_csv)
    tdf.loc[0, "y"] = 1 - int(tdf.loc[0, "y"])
    write_atomic(tampered_csv, tdf.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    mf_path = tamper_dir / "evidence_manifest.json"
    mf_doc = json.loads(mf_path.read_bytes())
    mf_doc["artifacts_sha256"]["joined_evaluation.csv"] = sha256(tampered_csv.read_bytes())
    write_atomic(mf_path, json.dumps(mf_doc, indent=2).encode("utf-8"))

    tamper_verifier = ArtifactReleaseVerifier(
        evidence_dir=tamper_dir,
        protocol_path=proto_path,
        root=root,
        store=store,
        client=client,
        expected_protocol_sha256=protocol.file_sha256,
        features_path=feats_path,
        labels_path=labels_path,
        verify_manifest=False,
        recompute_stats=True,
    )
    tamper_binding = build_release_binding(
        cfg,
        experiment_data_sha256=protocol.ab_test_features_sha256,
        experiment_config_sha256=sha256((tamper_dir / "experiment_config.json").read_bytes()),
    )
    tamper_rejected = False
    try:
        tamper_verifier.audit(str(decision["decision_id"]), tamper_binding)
    except RegistryError as exc:
        if "joined_evaluation.csv column 'y'" not in str(exc):
            raise
        tamper_rejected = True
    if not tamper_rejected:
        raise RuntimeError(
            "ArtifactReleaseVerifier failed to reject tampered joined_evaluation.csv"
        )

    row0 = feats.loc[:, list(FEATURE_COLUMNS)].iloc[0].to_dict()
    example: dict[str, object] = {
        str(k): (v.item() if hasattr(v, "item") else v) for k, v in row0.items()
    }
    outcome = apply_release_decision(
        root=root,
        client=client,
        protocol=protocol,
        evidence_dir=ev_dir,
        protocol_path=proto_path,
        release_decision=decision,
        store=store,
        operation_id="smoke-promote-v2",
        example_features=example,
        recompute_stats=True,
        features_path=feats_path,
        labels_path=labels_path,
        verify_manifest=False,
        expected_protocol_sha256=protocol.file_sha256,
    )
    if outcome["action"] != "promoted":
        raise RuntimeError(f"Expected promotion outcome, got {outcome}")
    champion_after_promote = aliases_for(client).get("champion")

    rb_lifecycle = RegistryLifecycle(root, client, settings.data_fingerprint)
    rb_journal = rb_lifecycle.rollback(
        operation_id="smoke-rollback-v1",
        current_version=pair["candidate_version"],
        promotion_id="smoke-promote-v2",
        reason="restore_baseline_after_smoke",
    )
    if rb_journal["status"] != "completed":
        raise RuntimeError(f"Rollback failed: {rb_journal}")
    champion_after_rollback = aliases_for(client).get("champion")

    # Восстанавливаем Staging v2 (challenger) для проверки перезапуска (Scenario 7).
    client.transition_model_version_stage(MODEL_NAME, pair["candidate_version"], STAGING)
    client.set_registered_model_alias(MODEL_NAME, CHALLENGER, pair["candidate_version"])
    stages_restored = {str(v.version): v.current_stage for v in versions_for(client)}

    return {
        "verdict": decision["verdict"],
        "tamper_rejected": tamper_rejected,
        "promoted_champion": champion_after_promote,
        "rolled_back_champion": champion_after_rollback,
        "stages_restored": stages_restored,
    }


def main() -> None:
    res = run_smoke_release_check(root=Path("/app"), tracking_uri="http://mlflow:5000")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
