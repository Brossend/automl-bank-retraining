"""Критерии выпуска кандидата, проверяемый ReleaseVerifier, Registry и MLflow-трекинг."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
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
    verify_closed_journal_and_join,
)
from src.ab_evaluation_figures import generate_evaluation_figures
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
from src.registry import RegistryError, resolve_production
from src.registry_lifecycle import RegistryLifecycle, ReleaseBinding, topology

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
    """Настоящий ReleaseVerifier для RegistryLifecycle с полной перепроверкой доказательств."""

    def __init__(
        self,
        *,
        evidence_dir: Path,
        protocol_path: Path,
        recompute_stats: bool = True,
    ) -> None:
        self.evidence_dir = evidence_dir.resolve()
        self.protocol_path = protocol_path.resolve()
        self.recompute_stats = recompute_stats

    def verify(self, decision_id: str, binding: ReleaseBinding) -> None:
        manifest_path = self.evidence_dir / "evidence_manifest.json"
        decision_path = self.evidence_dir / "release_decision.json"
        config_path = self.evidence_dir / "experiment_config.json"
        pred_log_path = self.evidence_dir / "prediction_log.csv"
        joined_path = self.evidence_dir / "joined_evaluation.csv"
        stats_path = self.evidence_dir / "statistical_tests.json"
        protocol_snap_path = self.evidence_dir / "protocol_snapshot.json"

        required = (
            manifest_path,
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

        manifest = dict(self._load_json(manifest_path))
        expected_hashes = dict(manifest.get("artifacts_sha256", {}))
        for name, target in (
            ("protocol_snapshot.json", protocol_snap_path),
            ("experiment_config.json", config_path),
            ("prediction_log.csv", pred_log_path),
            ("joined_evaluation.csv", joined_path),
            ("statistical_tests.json", stats_path),
            ("release_decision.json", decision_path),
        ):
            if expected_hashes.get(name) != sha256(target.read_bytes()):
                raise RegistryError(f"Evidence artifact checksum mismatch for {name}")

        protocol = load_evaluation_protocol(self.protocol_path.parents[1], self.protocol_path)
        if expected_hashes.get("ab_evaluation.json") != protocol.file_sha256:
            raise RegistryError("Statistical protocol SHA-256 disagrees with evidence manifest")
        if expected_hashes.get("ab_test_features.csv") != protocol.ab_test_features_sha256:
            raise RegistryError("Holdout features SHA-256 disagrees with approved protocol")
        if expected_hashes.get("ab_test_labels.csv") != protocol.ab_test_labels_sha256:
            raise RegistryError("Holdout labels SHA-256 disagrees with approved protocol")

        exp_config = dict(self._load_json(config_path))
        if exp_config.get("experiment_type") != "evaluation":
            raise RegistryError("Release promotion is forbidden for non-evaluation experiments")
        if exp_config.get("status") != "closed":
            raise RegistryError("Evaluation experiment must be closed before release promotion")
        expected_cfg = protocol.to_experiment_config()
        if exp_config.get("config_fingerprint") != expected_cfg.config_fingerprint:
            raise RegistryError("Experiment config fingerprint disagrees with protocol")

        expected_binding = build_release_binding(
            expected_cfg,
            experiment_data_sha256=protocol.ab_test_features_sha256,
            experiment_config_sha256=sha256(config_path.read_bytes()),
        )
        if binding != expected_binding:
            raise RegistryError("ReleaseBinding disagrees with verified experiment evidence")

        decision = dict(self._load_json(decision_path))
        if decision.get("decision_id") != decision_id:
            raise RegistryError(
                f"decision_id mismatch: {decision.get('decision_id')} != {decision_id}"
            )
        if decision.get("experiment_id") != protocol.experiment_id:
            raise RegistryError("Decision experiment_id disagrees with protocol")
        if decision.get("verdict") != "promote" or not decision.get("promote_allowed"):
            raise RegistryError(
                f"Release decision verdict is {decision.get('verdict')!r}, promotion denied"
            )
        if decision.get("statistical_algorithm_version") != protocol.statistical_algorithm_version:
            raise RegistryError("Statistical algorithm version mismatch in release decision")

        if self.recompute_stats:
            joined_df = pd.read_csv(joined_path)
            pred_df = pd.read_csv(pred_log_path, dtype=str, keep_default_na=False)
            if len(joined_df) != protocol.sample_size or len(pred_df) != protocol.sample_size:
                raise RegistryError("Recomputed row count disagrees with approved sample_size")
            if set(joined_df["row_id"].astype(str)) != set(pred_df["row_id"].astype(str)):
                raise RegistryError(
                    "Joined dataset row_id set disagrees with closed prediction log"
                )
            traffic, srm = compute_traffic_and_srm(
                joined_df,
                expected_weight_a=protocol.traffic_weight_a,
                srm_alpha=protocol.srm_alpha,
            )
            metrics_summary = compute_group_metrics(joined_df, threshold=protocol.threshold_a)
            perm = cluster_permutation_test(
                joined_df,
                n_permutations=protocol.permutation_repetitions,
                seed=protocol.statistical_random_seed,
            )
            boot = cluster_bootstrap(
                joined_df,
                n_bootstrap=protocol.bootstrap_repetitions,
                confidence_level=protocol.confidence_level,
                seed=protocol.statistical_random_seed,
            )
            recomputed = evaluate_promotion_criteria(
                protocol=protocol,
                integrity={
                    "all_checks_passed": True,
                    "prediction_coverage": 1.0,
                    "label_coverage": 1.0,
                    "unresolved_failures": 0,
                },
                traffic=traffic,
                srm=srm,
                metrics_summary=metrics_summary,
                perm_result=perm,
                boot_result=boot,
                versions_verified=True,
            )
            if recomputed["verdict"] != "promote":
                raise RegistryError(
                    f"Recomputed release verdict is {recomputed['verdict']!r}: "
                    f"{recomputed['reasons']}"
                )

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
        for active_exp in store.list_experiments(status="active"):
            if (
                active_exp.config.production_version == protocol.production_version
                and active_exp.config.candidate_version == protocol.candidate_version
            ):
                store.set_status(active_exp.config.experiment_id, "closed")
        verifier = ArtifactReleaseVerifier(
            evidence_dir=evidence_dir,
            protocol_path=protocol_path,
            recompute_stats=recompute_stats,
        )
        lifecycle = RegistryLifecycle(root, client, protocol.data_fingerprint, verifier=verifier)
        lifecycle_journal = lifecycle.promote(
            operation_id=operation_id,
            decision_id=str(release_decision["decision_id"]),
            binding=binding,
        )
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
    stored = store.get_experiment(protocol.experiment_id)
    if stored.status != "closed":
        raise EvaluationError(
            f"Evaluation experiment {protocol.experiment_id!r} must be closed before analysis"
        )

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
        store=store,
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
