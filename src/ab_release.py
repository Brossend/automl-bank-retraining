"""Критерии выпуска кандидата, проверяемый ReleaseVerifier, Registry и MLflow-трекинг."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from math import isclose
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.ab_config import build_release_binding
from src.ab_evaluation import (
    EvaluationError,
    EvaluationProtocol,
    features_map_from_frame,
    load_and_verify_holdout_features,
    load_and_verify_holdout_labels,
    load_evaluation_protocol,
    read_closed_snapshot,
    verify_closed_journal_and_join,
)
from src.ab_evaluation_figures import generate_evaluation_figures
from src.ab_models import verify_registry_topology
from src.ab_statistics import (
    business_interpretation,
    cluster_bootstrap,
    cluster_permutation_test,
    compute_group_metrics,
    compute_traffic_and_srm,
    secondary_statistical_tests,
)
from src.ab_store import ABStore
from src.download_data import sha256, write_atomic
from src.inference import predict_registered
from src.prepare_data import json_bytes
from src.registry import (
    MODEL_NAME,
    RegistryError,
    resolve_production,
    validate_model_version,
    validate_signature,
)
from src.registry_lifecycle import RegistryLifecycle, ReleaseBinding, topology

HISTORICAL_EVAL_EXPERIMENT_ID = "ab-eval-stage9-50-50"
HISTORICAL_PROTOCOL_COMMIT = "6378eeb226c57552ac38fea79f265629ce801656"
HISTORICAL_PROTOCOL_SHA256 = "3ccf83798d421a98167b9dba7d33b6a7e18493f52591b9f8c39c97a241e0baea"

LOGGER = logging.getLogger(__name__)


def evaluate_promotion_criteria(
    *,
    protocol: EvaluationProtocol,
    integrity: dict[str, Any],
    traffic: dict[str, Any],
    srm: dict[str, Any],
    metrics_summary: dict[str, Any],
    perm_result: dict[str, Any],
    boot_result: dict[str, Any],
    versions_verified: bool = True,
) -> dict[str, Any]:
    """Вынести строгий verdict (promote/invalid/inconclusive/retain_production) без округления."""
    f1_a = metrics_summary["model_a"]["f1"]
    f1_b = metrics_summary["model_b"]["f1"]
    roc_a = metrics_summary["model_a"]["roc_auc"]
    roc_b = metrics_summary["model_b"]["roc_auc"]
    delta_f1 = metrics_summary["delta_f1"]
    delta_roc = metrics_summary["delta_roc_auc"]
    p_value = float(perm_result["p_value"])
    ci_low = float(boot_result["ci_low"])
    ci_high = float(boot_result["ci_high"])

    integrity_ok = (
        bool(integrity.get("all_checks_passed"))
        and float(integrity.get("prediction_coverage", 0.0))
        >= protocol.required_prediction_coverage
        and float(integrity.get("label_coverage", 0.0)) >= protocol.required_label_coverage
        and int(integrity.get("unresolved_failures", 1)) == 0
        and bool(traffic.get("disjoint_assignment_units", False))
        and versions_verified
    )
    srm_ok = not bool(srm.get("srm_detected", True))

    f1_defined = f1_a is not None and f1_b is not None and delta_f1 is not None
    roc_defined = roc_a is not None and roc_b is not None and delta_roc is not None

    checks = {
        "protocol_and_versions_verified": versions_verified,
        "full_prediction_and_label_coverage": (
            float(integrity.get("prediction_coverage", 0.0)) == 1.0
            and float(integrity.get("label_coverage", 0.0)) == 1.0
        ),
        "integrity_checks_passed": integrity_ok,
        "no_unexplained_srm": srm_ok,
        "f1_gain_meets_min_threshold": bool(
            f1_defined and float(delta_f1) >= protocol.min_observed_f1_improvement
        ),
        "permutation_p_value_significant": p_value < protocol.alpha,
        "bootstrap_ci_low_positive": ci_low > 0.0,
        "roc_auc_non_degradation": bool(
            roc_defined and float(roc_b) >= float(roc_a) - protocol.max_observed_roc_auc_loss
        ),
    }

    reasons: list[str] = []
    if not integrity_ok or not srm_ok or not f1_defined or not roc_defined:
        verdict = "invalid"
        if not integrity_ok:
            reasons.append("Integrity, coverage, or model provenance checks failed")
        if not srm_ok:
            reasons.append(f"Sample Ratio Mismatch detected (p={srm.get('p_value')})")
        if not f1_defined or not roc_defined:
            reasons.append("Primary quality metrics (F1 or ROC-AUC) are undefined")
    elif all(checks.values()):
        verdict = "promote"
        reasons.append(
            "All statistical, quality, integrity, SRM, and artifact verification criteria passed"
        )
    else:
        if not checks["f1_gain_meets_min_threshold"]:
            reasons.append(
                f"Observed delta_F1 ({delta_f1}) is below minimum threshold "
                f"{protocol.min_observed_f1_improvement}"
            )
        if not checks["permutation_p_value_significant"]:
            reasons.append(
                f"Primary cluster permutation p-value ({p_value}) is not < {protocol.alpha}"
            )
        if not checks["bootstrap_ci_low_positive"]:
            reasons.append(f"95% cluster bootstrap CI lower bound ({ci_low}) is not strictly > 0")
        if not checks["roc_auc_non_degradation"]:
            reasons.append(
                f"ROC-AUC_B ({roc_b}) fell below ROC-AUC_A - {protocol.max_observed_roc_auc_loss}"
            )
        if (
            f1_defined
            and float(delta_f1) > 0.0
            and checks["roc_auc_non_degradation"]
            and (
                not checks["permutation_p_value_significant"]
                or not checks["bootstrap_ci_low_positive"]
            )
        ):
            verdict = "inconclusive"
            reasons.append(
                "Positive observed F1 difference is statistically inconclusive; this does not "
                "prove model equality"
            )
        else:
            verdict = "retain_production"

    return {
        "decision_id": f"{protocol.experiment_id}-decision-v{protocol.protocol_version}",
        "experiment_id": protocol.experiment_id,
        "experiment_type": protocol.experiment_type,
        "model_name": protocol.model_name,
        "production_version": protocol.production_version,
        "candidate_version": protocol.candidate_version,
        "production_run_id": protocol.production_run_id,
        "candidate_run_id": protocol.candidate_run_id,
        "production_sha256": protocol.production_sha256,
        "candidate_sha256": protocol.candidate_sha256,
        "data_fingerprint": protocol.data_fingerprint,
        "training_fingerprint": protocol.training_fingerprint,
        "statistical_algorithm_version": protocol.statistical_algorithm_version,
        "verdict": verdict,
        "promote_allowed": verdict == "promote",
        "reasons": reasons,
        "checks": checks,
        "summary_numbers": {
            "f1_a": f1_a,
            "f1_b": f1_b,
            "delta_f1": delta_f1,
            "roc_auc_a": roc_a,
            "roc_auc_b": roc_b,
            "delta_roc_auc": delta_roc,
            "permutation_p_value": p_value,
            "bootstrap_ci_low": ci_low,
            "bootstrap_ci_high": ci_high,
            "srm_p_value": float(srm["p_value"]),
        },
        "decided_at_utc": datetime.now(UTC).isoformat(),
    }


class ArtifactReleaseVerifier:
    """Настоящий ReleaseVerifier с перепроверкой первичных источников, SQLite и статистики."""

    def __init__(
        self,
        *,
        evidence_dir: Path,
        protocol_path: Path,
        root: Path | None = None,
        store: ABStore | None = None,
        client: MlflowClient | None = None,
        expected_protocol_sha256: str | None = None,
        features_path: Path | None = None,
        labels_path: Path | None = None,
        verify_manifest: bool = True,
        recompute_stats: bool = True,
    ) -> None:
        self.evidence_dir = evidence_dir.resolve()
        self.protocol_path = protocol_path.resolve()
        self.root = (root if root is not None else self.protocol_path.parents[1]).resolve()
        self.store = store
        self.client = client
        self.expected_protocol_sha256 = expected_protocol_sha256
        self.features_path = features_path.resolve() if features_path is not None else None
        self.labels_path = labels_path.resolve() if labels_path is not None else None
        self.verify_manifest = verify_manifest
        self.recompute_stats = recompute_stats

    def _run_verification(
        self, decision_id: str, binding: ReleaseBinding, *, require_promote: bool
    ) -> dict[str, Any]:
        if not self.recompute_stats:
            raise RegistryError(
                "Skipping statistics recomputation is forbidden in release verification"
            )
        if require_promote and self.client is None:
            raise RegistryError("Promotion requires a live MLflow Registry client")

        decision_path = self.evidence_dir / "release_decision.json"
        config_path = self.evidence_dir / "experiment_config.json"
        pred_log_path = self.evidence_dir / "prediction_log.csv"
        joined_path = self.evidence_dir / "joined_evaluation.csv"
        stats_path = self.evidence_dir / "statistical_tests.json"
        protocol_snap_path = self.evidence_dir / "protocol_snapshot.json"

        required = (
            decision_path,
            config_path,
            pred_log_path,
            joined_path,
            stats_path,
            protocol_snap_path,
        )
        for path in required:
            if not path.is_file():
                raise RegistryError(f"Missing release evidence artifact: {path}")

        try:
            protocol = load_evaluation_protocol(self.root, self.protocol_path)
        except EvaluationError as exc:
            raise RegistryError(f"Approved evaluation protocol validation failed: {exc}") from exc

        trusted_protocol = self._verify_protocol_anchor(protocol, require_promote=require_promote)

        proto_snap = dict(self._load_json(protocol_snap_path))
        if (
            proto_snap.get("protocol_file_sha256") != protocol.file_sha256
            or proto_snap.get("protocol_canonical_sha256") != protocol.canonical_sha256
        ):
            raise RegistryError("protocol_snapshot.json disagrees with approved protocol")
        for key, expected_val in protocol.raw_document.items():
            if proto_snap.get(key) != expected_val:
                raise RegistryError(f"protocol_snapshot field {key!r} differs from protocol")

        exp_config = dict(self._load_json(config_path))
        if exp_config.get("experiment_type") != "evaluation":
            raise RegistryError("Release verification is forbidden for non-evaluation experiments")
        if exp_config.get("status") != "closed":
            raise RegistryError("Evaluation experiment must be closed before release verification")
        expected_cfg = protocol.to_experiment_config()
        if exp_config.get("config_fingerprint") != expected_cfg.config_fingerprint:
            raise RegistryError("Experiment config fingerprint disagrees with protocol")

        eval_store = (
            self.store if self.store is not None else ABStore(protocol.db_path, read_only=True)
        )
        authoritative_store = eval_store.db_path.resolve() == protocol.db_path
        if require_promote and not authoritative_store:
            raise RegistryError(
                "Promotion requires the SQLite store pinned by the approved protocol"
            )

        try:
            snapshot = read_closed_snapshot(eval_store, protocol)
            if exp_config != snapshot.experiment.public_document():
                raise EvaluationError("experiment_config.json disagrees with the closed SQLite row")
            features_df = load_and_verify_holdout_features(
                self.root,
                protocol,
                features_path=self.features_path,
                verify_manifest=self.verify_manifest,
            )
            labels_df = load_and_verify_holdout_labels(
                self.root,
                protocol,
                set(features_df["row_id"].astype(str)),
                labels_path=self.labels_path,
                verify_manifest=self.verify_manifest,
            )
            rebuilt_df, integrity = verify_closed_journal_and_join(
                snapshot=snapshot,
                protocol=protocol,
                features_df=features_df,
                labels_df=labels_df,
                prediction_log_path=pred_log_path,
            )
        except EvaluationError as exc:
            raise RegistryError(
                f"Primary source / closed journal verification failed: {exc}"
            ) from exc

        joined_df = pd.read_csv(joined_path)
        if len(joined_df) != len(rebuilt_df):
            raise RegistryError("joined_evaluation.csv row count disagrees with rebuilt dataset")
        rebuilt_cmp = rebuilt_df.sort_values("row_id").reset_index(drop=True)
        joined_cmp = joined_df.sort_values("row_id").reset_index(drop=True)
        for col in (
            "row_id",
            "request_id",
            "assignment_unit_id",
            "assignment_bucket",
            "assigned_group",
            "model_version",
            "model_run_id",
            "model_sha256",
            "configuration_fingerprint",
            "input_fingerprint",
            "prediction",
            "y",
        ):
            if not rebuilt_cmp[col].astype(str).equals(joined_cmp[col].astype(str)):
                raise RegistryError(f"joined_evaluation.csv column {col!r} was tampered or stale")
        for col in ("probability_yes", "threshold"):
            diff = (rebuilt_cmp[col].astype(float) - joined_cmp[col].astype(float)).abs()
            if not bool((diff <= 1e-12).all()):
                raise RegistryError(
                    f"joined_evaluation.csv {col!r} values disagree with closed log"
                )

        versions_verified = (
            binding.production_version == protocol.production_version
            and binding.candidate_version == protocol.candidate_version
            and binding.production_sha256 == protocol.production_sha256
            and binding.candidate_sha256 == protocol.candidate_sha256
            and binding.data_fingerprint == protocol.data_fingerprint
            and binding.training_fingerprint == protocol.training_fingerprint
        )
        if self.client is not None:
            mlflow.set_tracking_uri(str(self.client.tracking_uri))
            mlflow.set_registry_uri(str(self.client.tracking_uri))
            # Lifecycle checks topology on entry and against checkpoints on recovery.
            if not require_promote:
                verify_registry_topology(self.client, expected_cfg)
            mv_a = self.client.get_model_version(MODEL_NAME, binding.production_version)
            mv_b = self.client.get_model_version(MODEL_NAME, binding.candidate_version)
            sha_a = validate_model_version(self.client, mv_a, protocol.data_fingerprint)
            sha_b = validate_model_version(self.client, mv_b, protocol.data_fingerprint)
            validate_signature(f"models:/{MODEL_NAME}/{binding.production_version}")
            validate_signature(f"models:/{MODEL_NAME}/{binding.candidate_version}")
            versions_verified = versions_verified and (
                sha_a == binding.production_sha256
                and sha_b == binding.candidate_sha256
                and mv_a.run_id == protocol.production_run_id
                and mv_b.run_id == protocol.candidate_run_id
                and mv_b.tags.get("training_fingerprint") == protocol.training_fingerprint
            )

        expected_binding = build_release_binding(
            expected_cfg,
            experiment_data_sha256=str(integrity["features_sha256"]),
            experiment_config_sha256=sha256(config_path.read_bytes()),
        )
        if binding != expected_binding or not versions_verified:
            raise RegistryError("ReleaseBinding disagrees with verified experiment or models")

        traffic, srm = compute_traffic_and_srm(
            rebuilt_df,
            expected_weight_a=protocol.traffic_weight_a,
            srm_alpha=protocol.srm_alpha,
        )
        metrics_summary = compute_group_metrics(rebuilt_df, threshold=protocol.threshold_a)
        perm = cluster_permutation_test(
            rebuilt_df,
            n_permutations=protocol.permutation_repetitions,
            seed=protocol.statistical_random_seed,
        )
        boot = cluster_bootstrap(
            rebuilt_df,
            n_bootstrap=protocol.bootstrap_repetitions,
            confidence_level=protocol.confidence_level,
            seed=protocol.statistical_random_seed,
        )
        recomputed = evaluate_promotion_criteria(
            protocol=protocol,
            integrity=integrity,
            traffic=traffic,
            srm=srm,
            metrics_summary=metrics_summary,
            perm_result=perm,
            boot_result=boot,
            versions_verified=versions_verified,
        )

        decision = dict(self._load_json(decision_path))
        if decision.get("decision_id") != decision_id:
            raise RegistryError(
                f"decision_id mismatch: {decision.get('decision_id')} != {decision_id}"
            )
        if decision.get("experiment_id") != protocol.experiment_id:
            raise RegistryError("Decision experiment_id disagrees with protocol")
        if decision.get("statistical_algorithm_version") != protocol.statistical_algorithm_version:
            raise RegistryError("Statistical algorithm version mismatch in release decision")
        if (
            decision.get("verdict") != recomputed["verdict"]
            or decision.get("promote_allowed") is not recomputed["promote_allowed"]
        ):
            raise RegistryError(
                f"Saved release_decision verdict {decision.get('verdict')!r} disagrees with "
                f"recomputed verdict {recomputed['verdict']!r}"
            )
        for key, val in recomputed["summary_numbers"].items():
            saved_val = decision.get("summary_numbers", {}).get(key)
            if saved_val is None or not isclose(
                float(saved_val), float(val), rel_tol=0.0, abs_tol=1e-12
            ):
                raise RegistryError(f"Saved decision metric {key!r} disagrees with recomputation")

        if require_promote and (
            recomputed["verdict"] != "promote" or not recomputed["promote_allowed"]
        ):
            raise RegistryError(
                f"Release decision verdict is {recomputed['verdict']!r}: {recomputed['reasons']}"
            )

        return {
            "audit_passed": True,
            "decision_id": decision_id,
            "experiment_id": protocol.experiment_id,
            "protocol_sha256": protocol.file_sha256,
            "integrity": integrity,
            "srm": srm,
            "recomputed_verdict": recomputed["verdict"],
            "promote_allowed": (
                recomputed["promote_allowed"]
                and self.client is not None
                and trusted_protocol
                and authoritative_store
            ),
            "registry_verified": self.client is not None,
            "trusted_protocol_verified": trusted_protocol,
            "checks": recomputed["checks"],
            "summary_numbers": recomputed["summary_numbers"],
            "reasons": recomputed["reasons"],
        }

    def verify(self, decision_id: str, binding: ReleaseBinding) -> None:
        self._run_verification(decision_id, binding, require_promote=True)

    def audit(self, decision_id: str, binding: ReleaseBinding) -> dict[str, Any]:
        return self._run_verification(decision_id, binding, require_promote=False)

    def _verify_protocol_anchor(
        self, protocol: EvaluationProtocol, *, require_promote: bool
    ) -> bool:
        anchor = self.expected_protocol_sha256
        if protocol.experiment_id == HISTORICAL_EVAL_EXPERIMENT_ID:
            anchor = HISTORICAL_PROTOCOL_SHA256
        if anchor is None:
            if require_promote:
                raise RegistryError("Promotion requires a trusted protocol SHA-256 anchor")
            return False
        elif protocol.file_sha256 != anchor:
            raise RegistryError("Evaluation protocol SHA-256 mismatch against trusted anchor")
        return True

    @staticmethod
    def _load_json(path: Path) -> Any:
        import json

        return json.loads(path.read_bytes())


def apply_release_decision(
    *,
    root: Path,
    client: MlflowClient,
    protocol: EvaluationProtocol,
    evidence_dir: Path,
    protocol_path: Path,
    release_decision: dict[str, Any],
    store: ABStore,
    operation_id: str,
    example_features: dict[str, object],
    recompute_stats: bool = True,
    features_path: Path | None = None,
    labels_path: Path | None = None,
    verify_manifest: bool = True,
    expected_protocol_sha256: str | None = None,
) -> dict[str, Any]:
    """Применить итог A/B к MLflow Model Registry (promote только при verdict=='promote')."""
    before_topology = topology(client)
    write_atomic(evidence_dir / "registry_before.json", json_bytes(before_topology))

    verdict = str(release_decision["verdict"])
    config = protocol.to_experiment_config()
    config_sha = sha256((evidence_dir / "experiment_config.json").read_bytes())
    binding = build_release_binding(
        config,
        experiment_data_sha256=protocol.ab_test_features_sha256,
        experiment_config_sha256=config_sha,
    )
    write_atomic(
        evidence_dir / "release_binding.json",
        json_bytes(
            {
                "production_version": binding.production_version,
                "candidate_version": binding.candidate_version,
                "production_sha256": binding.production_sha256,
                "candidate_sha256": binding.candidate_sha256,
                "data_fingerprint": binding.data_fingerprint,
                "training_fingerprint": binding.training_fingerprint,
                "experiment_data_sha256": binding.experiment_data_sha256,
                "experiment_config_sha256": binding.experiment_config_sha256,
            }
        ),
    )

    if verdict == "promote":
        if not recompute_stats:
            raise RegistryError(
                "Skipping statistics recomputation is forbidden in release promotion"
            )
        verifier = ArtifactReleaseVerifier(
            evidence_dir=evidence_dir,
            protocol_path=protocol_path,
            root=root,
            store=store,
            client=client,
            expected_protocol_sha256=expected_protocol_sha256,
            features_path=features_path,
            labels_path=labels_path,
            verify_manifest=verify_manifest,
            recompute_stats=recompute_stats,
        )
        lifecycle = RegistryLifecycle(root, client, protocol.data_fingerprint, verifier=verifier)
        lifecycle_journal = lifecycle.promote(
            operation_id=operation_id,
            decision_id=str(release_decision["decision_id"]),
            binding=binding,
        )
        for active_exp in store.list_experiments(status="active"):
            if (
                active_exp.config.production_version == protocol.production_version
                and active_exp.config.candidate_version == protocol.candidate_version
            ):
                store.set_status(active_exp.config.experiment_id, "closed")
        after_topology = topology(client)
        prod_after = resolve_production(client)
        pred_out, pred_ver, pred_thr = predict_registered(
            example_features,
            str(prod_after.version),
            str(client.tracking_uri),
        )
        result: dict[str, Any] = {
            "action": "promoted",
            "operation_id": operation_id,
            "decision_id": release_decision["decision_id"],
            "lifecycle_journal": lifecycle_journal,
            "production_inference_check": {
                **pred_out,
                "model_version": pred_ver,
                "threshold": pred_thr,
            },
            "registry_before": before_topology,
            "registry_after": after_topology,
        }
    else:
        after_topology = topology(client)
        result = {
            "action": "retained_production_no_promotion",
            "operation_id": None,
            "decision_id": release_decision["decision_id"],
            "verdict": verdict,
            "reasons": release_decision["reasons"],
            "registry_before": before_topology,
            "registry_after": after_topology,
        }

    write_atomic(evidence_dir / "registry_after.json", json_bytes(after_topology))
    return result


def log_evaluation_to_mlflow(
    *,
    tracking_uri: str,
    protocol: EvaluationProtocol,
    evidence_dir: Path,
    figures_dir: Path,
    replay_summary: dict[str, Any],
    integrity: dict[str, Any],
    traffic: dict[str, Any],
    srm: dict[str, Any],
    metrics_summary: dict[str, Any],
    perm_result: dict[str, Any],
    boot_result: dict[str, Any],
    secondary_tests: list[dict[str, Any]],
    release_decision: dict[str, Any],
    registry_outcome: dict[str, Any],
) -> dict[str, str]:
    """Залогировать итоги и доказательные артефакты (без holdout CSV) в MLflow."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    exp = mlflow.set_experiment(protocol.mlflow_experiment)

    mod_a = metrics_summary["model_a"]
    mod_b = metrics_summary["model_b"]
    with mlflow.start_run(
        experiment_id=exp.experiment_id,
        run_name=f"eval-{protocol.experiment_id}",
        tags={
            "artifact_role": "ab_evaluation",
            "experiment_id": protocol.experiment_id,
            "verdict": str(release_decision["verdict"]),
            "registry_action": str(registry_outcome["action"]),
            "production_version": protocol.production_version,
            "candidate_version": protocol.candidate_version,
            "protocol_sha256": protocol.file_sha256,
            "registry_operation_id": str(registry_outcome.get("operation_id") or "none"),
        },
    ) as run:
        mlflow.log_params(
            {
                "experiment_id": protocol.experiment_id,
                "production_version": protocol.production_version,
                "candidate_version": protocol.candidate_version,
                "production_run_id": protocol.production_run_id,
                "candidate_run_id": protocol.candidate_run_id,
                "sample_size": protocol.sample_size,
                "traffic_weight_a": protocol.traffic_weight_a,
                "traffic_weight_b": protocol.traffic_weight_b,
                "assignment_seed": protocol.assignment_seed,
                "statistical_random_seed": protocol.statistical_random_seed,
                "permutation_repetitions": protocol.permutation_repetitions,
                "bootstrap_repetitions": protocol.bootstrap_repetitions,
                "verdict": str(release_decision["verdict"]),
                "blocking_reasons": "; ".join(release_decision["reasons"])[:450],
            }
        )
        metrics_to_log: dict[str, float] = {
            "group_a_rows": float(traffic["rows"]["A"]),
            "group_b_rows": float(traffic["rows"]["B"]),
            "group_a_units": float(traffic["assignment_units"]["A"]),
            "group_b_units": float(traffic["assignment_units"]["B"]),
            "successful_predictions": float(integrity["unique_row_ids"]),
            "failed_requests": float(integrity["unresolved_failures"]),
            "prediction_coverage": float(integrity["prediction_coverage"]),
            "label_coverage": float(integrity["label_coverage"]),
            "srm_p_value": float(srm["p_value"]),
            "primary_permutation_p_value": float(perm_result["p_value"]),
            "bootstrap_ci_low": float(boot_result["ci_low"]),
            "bootstrap_ci_high": float(boot_result["ci_high"]),
            "welch_t_p_value": float(secondary_tests[0]["p_value"]),
            "singleton_chi2_p_value": float(secondary_tests[1]["chi2_p_value"]),
        }
        for prefix, m in (("a", mod_a), ("b", mod_b)):
            for key in (
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
            ):
                if m[key] is not None:
                    metrics_to_log[f"model_{prefix}_{key}"] = float(m[key])
        if metrics_summary["delta_f1"] is not None:
            metrics_to_log["delta_f1"] = float(metrics_summary["delta_f1"])
        if metrics_summary["delta_roc_auc"] is not None:
            metrics_to_log["delta_roc_auc"] = float(metrics_summary["delta_roc_auc"])
        mlflow.log_metrics(metrics_to_log)

        for filename in (
            "protocol_snapshot.json",
            "experiment_config.json",
            "replay_summary.json",
            "integrity_checks.json",
            "traffic_distribution.json",
            "srm_test.json",
            "metrics.json",
            "metrics_comparison.csv",
            "confusion_matrices.json",
            "statistical_tests.json",
            "bootstrap_summary.json",
            "release_decision.json",
            "release_binding.json",
            "evidence_manifest.json",
            "registry_before.json",
            "registry_after.json",
        ):
            fpath = evidence_dir / filename
            if fpath.is_file():
                mlflow.log_artifact(str(fpath), "evaluation_reports")
        for png in sorted(figures_dir.glob("*.png")):
            if not png.name.startswith("screenshot_"):
                mlflow.log_artifact(str(png), "evaluation_figures")

    return {
        "mlflow_experiment_id": str(exp.experiment_id),
        "mlflow_experiment_name": protocol.mlflow_experiment,
        "mlflow_run_id": str(run.info.run_id),
    }


def run_offline_evaluation_analysis(
    *,
    root: Path,
    protocol: EvaluationProtocol,
    store: ABStore,
    evidence_dir: Path,
    figures_dir: Path,
    features_path: Path | None = None,
    labels_path: Path | None = None,
    verify_manifest: bool = True,
) -> dict[str, Any]:
    """Закрытый анализ завершённого A/B-эксперимента, воспроизводимый при повторном запуске."""
    snapshot = read_closed_snapshot(store, protocol)

    evidence_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Экспорт закрытого журнала без меток y.
    store.export_experiment(protocol.experiment_id, evidence_dir)
    pred_log_path = evidence_dir / "prediction_log.csv"
    exp_cfg_path = evidence_dir / "experiment_config.json"
    proto_snap_path = evidence_dir / "protocol_snapshot.json"
    write_atomic(
        proto_snap_path,
        json_bytes(
            {
                **protocol.raw_document,
                "protocol_file_sha256": protocol.file_sha256,
                "protocol_canonical_sha256": protocol.canonical_sha256,
            }
        ),
    )

    # 2. Верификация признаков и экспорт локального 15-признакового журнала входов без y.
    features_df = load_and_verify_holdout_features(
        root, protocol, features_path=features_path, verify_manifest=verify_manifest
    )
    input_log_path = evidence_dir / "input_log.csv"
    input_export = store.export_joined_inputs(
        protocol.experiment_id, features_map_from_frame(features_df), input_log_path
    )

    # 3. Открытие ab_test_labels.csv только после закрытия и экспорта журнала.
    expected_row_ids = set(features_df["row_id"].astype(str))
    labels_df = load_and_verify_holdout_labels(
        root,
        protocol,
        expected_row_ids,
        labels_path=labels_path,
        verify_manifest=verify_manifest,
    )

    # 4. Строгая проверка закрытого журнала и объединение 1-to-1 по row_id.
    joined_df, integrity = verify_closed_journal_and_join(
        snapshot=snapshot,
        protocol=protocol,
        features_df=features_df,
        labels_df=labels_df,
        prediction_log_path=pred_log_path,
    )
    joined_path = evidence_dir / "joined_evaluation.csv"
    joined_bytes = joined_df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    write_atomic(joined_path, joined_bytes)

    # 5. Статистический анализ, SRM, метрики, бизнес-интерпретация, решение.
    traffic, srm = compute_traffic_and_srm(
        joined_df,
        expected_weight_a=protocol.traffic_weight_a,
        srm_alpha=protocol.srm_alpha,
    )
    metrics_summary = compute_group_metrics(joined_df, threshold=protocol.threshold_a)
    perm_result = cluster_permutation_test(
        joined_df,
        n_permutations=protocol.permutation_repetitions,
        seed=protocol.statistical_random_seed,
    )
    boot_result = cluster_bootstrap(
        joined_df,
        n_bootstrap=protocol.bootstrap_repetitions,
        confidence_level=protocol.confidence_level,
        seed=protocol.statistical_random_seed,
    )
    sec_tests = secondary_statistical_tests(joined_df)
    biz = business_interpretation(joined_df, metrics_summary)
    decision = evaluate_promotion_criteria(
        protocol=protocol,
        integrity=integrity,
        traffic=traffic,
        srm=srm,
        metrics_summary=metrics_summary,
        perm_result=perm_result,
        boot_result=boot_result,
        versions_verified=True,
    )

    # 6. Сохранение всех доказательных JSON/CSV файлов.
    write_atomic(evidence_dir / "integrity_checks.json", json_bytes(integrity))
    write_atomic(evidence_dir / "traffic_distribution.json", json_bytes(traffic))
    write_atomic(evidence_dir / "srm_test.json", json_bytes(srm))
    write_atomic(evidence_dir / "metrics.json", json_bytes(metrics_summary))
    pd.DataFrame(metrics_summary["comparison"]).to_csv(
        evidence_dir / "metrics_comparison.csv", index=False, lineterminator="\n"
    )
    write_atomic(
        evidence_dir / "confusion_matrices.json",
        json_bytes(
            {
                "class_order": metrics_summary["class_order"],
                "model_a": metrics_summary["model_a"]["confusion_matrix"],
                "model_b": metrics_summary["model_b"]["confusion_matrix"],
            }
        ),
    )
    perm_compact = {k: v for k, v in perm_result.items() if k != "permutation_deltas"}
    boot_compact = {k: v for k, v in boot_result.items() if k != "bootstrap_deltas"}
    write_atomic(
        evidence_dir / "statistical_tests.json",
        json_bytes(
            {
                "primary_permutation_test": perm_compact,
                "cluster_bootstrap": boot_compact,
                "secondary_tests": sec_tests,
                "business_interpretation": biz,
            }
        ),
    )
    write_atomic(evidence_dir / "bootstrap_summary.json", json_bytes(boot_compact))
    write_atomic(evidence_dir / "release_decision.json", json_bytes(decision))

    artifact_hashes = {
        "ab_evaluation.json": protocol.file_sha256,
        "ab_test_features.csv": str(integrity["features_sha256"]),
        "ab_test_labels.csv": str(integrity["labels_sha256"]),
        "protocol_snapshot.json": sha256(proto_snap_path.read_bytes()),
        "experiment_config.json": sha256(exp_cfg_path.read_bytes()),
        "prediction_log.csv": sha256(pred_log_path.read_bytes()),
        "input_log.csv": str(input_export["sha256"]),
        "joined_evaluation.csv": sha256(joined_path.read_bytes()),
        "integrity_checks.json": sha256((evidence_dir / "integrity_checks.json").read_bytes()),
        "traffic_distribution.json": sha256(
            (evidence_dir / "traffic_distribution.json").read_bytes()
        ),
        "srm_test.json": sha256((evidence_dir / "srm_test.json").read_bytes()),
        "metrics.json": sha256((evidence_dir / "metrics.json").read_bytes()),
        "metrics_comparison.csv": sha256((evidence_dir / "metrics_comparison.csv").read_bytes()),
        "confusion_matrices.json": sha256((evidence_dir / "confusion_matrices.json").read_bytes()),
        "statistical_tests.json": sha256((evidence_dir / "statistical_tests.json").read_bytes()),
        "bootstrap_summary.json": sha256((evidence_dir / "bootstrap_summary.json").read_bytes()),
        "release_decision.json": sha256((evidence_dir / "release_decision.json").read_bytes()),
    }
    write_atomic(
        evidence_dir / "evidence_manifest.json",
        json_bytes(
            {
                "experiment_id": protocol.experiment_id,
                "decision_id": decision["decision_id"],
                "verdict": decision["verdict"],
                "statistical_algorithm_version": protocol.statistical_algorithm_version,
                "artifacts_sha256": artifact_hashes,
            }
        ),
    )

    figures = generate_evaluation_figures(
        df=joined_df,
        traffic=traffic,
        metrics_summary=metrics_summary,
        perm_result=perm_result,
        boot_result=boot_result,
        release_decision=decision,
        output_dir=figures_dir,
    )
    return {
        "integrity": integrity,
        "traffic": traffic,
        "srm": srm,
        "metrics": metrics_summary,
        "permutation_test": perm_compact,
        "bootstrap": boot_compact,
        "secondary_tests": sec_tests,
        "business_interpretation": biz,
        "release_decision": decision,
        "figures": [str(p) for p in figures],
        "evidence_dir": str(evidence_dir),
    }
