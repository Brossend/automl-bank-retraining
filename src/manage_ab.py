"""CLI управления A/B-экспериментами, их активацией, закрытием и экспортом."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient

from src.ab_config import (
    ABConfigError,
    RouterSettings,
    build_experiment_config,
    build_stage9_evaluation_draft,
    load_router_settings,
    validate_experiment_id,
)
from src.ab_evaluation import (
    EvaluationError,
    load_and_verify_holdout_features,
    load_evaluation_protocol,
    verify_experiment_against_protocol,
)
from src.ab_models import ModelUnavailableError, load_verified_bundle, resolve_current_pair
from src.ab_release import (
    ArtifactReleaseVerifier,
    apply_release_decision,
    log_evaluation_to_mlflow,
    run_offline_evaluation_analysis,
)
from src.ab_replay import ReplayError, run_http_replay
from src.ab_store import ABStore, ExperimentConflictError, ExperimentNotFoundError, StoreError
from src.download_data import write_atomic
from src.prepare_data import json_bytes
from src.registry import RegistryError

LOGGER = logging.getLogger(__name__)


def _effective_settings(args: argparse.Namespace) -> RouterSettings:
    root = args.root.resolve()
    base = load_router_settings(root, getattr(args, "config", None))
    db_arg = getattr(args, "db_path", None)
    uri_arg = getattr(args, "tracking_uri", None)
    db_path = (
        (root / db_arg).resolve()
        if db_arg is not None and not db_arg.is_absolute()
        else (db_arg or base.db_path)
    )
    return RouterSettings(
        host=base.host,
        port=base.port,
        db_path=db_path,
        tracking_uri=(uri_arg or base.tracking_uri).rstrip("/"),
        model_name=base.model_name,
        data_fingerprint=base.data_fingerprint,
        schema_version=base.schema_version,
        positive_class=base.positive_class,
        threshold=base.threshold,
        assignment_seed=base.assignment_seed,
        assignment_algorithm=base.assignment_algorithm,
        max_content_length_bytes=base.max_content_length_bytes,
        verify_topology_on_predict=base.verify_topology_on_predict,
        demo_mlflow_experiment=base.demo_mlflow_experiment,
        evaluation_protocol_draft=base.evaluation_protocol_draft,
    )


def _client(settings: RouterSettings) -> MlflowClient:
    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_registry_uri(settings.tracking_uri)
    return MlflowClient(tracking_uri=settings.tracking_uri, registry_uri=settings.tracking_uri)


def audit_evaluation(args: argparse.Namespace, settings: RouterSettings) -> dict[str, Any]:
    root = args.root.resolve()
    protocol_path = args.protocol or (root / "config/ab_evaluation.json")
    protocol = load_evaluation_protocol(root, protocol_path)
    target_db = settings.db_path if args.db_path is not None else protocol.db_path
    eval_store = ABStore(target_db, read_only=True)
    evidence_dir = (
        args.evidence_dir
        if args.evidence_dir.is_absolute()
        else (root / args.evidence_dir).resolve()
    )
    from src.ab_config import build_release_binding
    from src.download_data import sha256

    decision = json.loads((evidence_dir / "release_decision.json").read_bytes())
    binding = build_release_binding(
        protocol.to_experiment_config(),
        experiment_data_sha256=protocol.ab_test_features_sha256,
        experiment_config_sha256=sha256((evidence_dir / "experiment_config.json").read_bytes()),
    )
    client = _client(settings) if not args.offline_only else None
    verifier = ArtifactReleaseVerifier(
        evidence_dir=evidence_dir,
        protocol_path=protocol_path,
        root=root,
        store=eval_store,
        client=client,
        recompute_stats=True,
        expected_protocol_sha256=args.expected_protocol_sha256,
    )
    audit_report = verifier.audit(str(decision["decision_id"]), binding)
    if args.output:
        out_path = args.output if args.output.is_absolute() else (root / args.output).resolve()
        write_atomic(out_path, json_bytes(audit_report))
    return {"status": "audited", "audit": audit_report}


def run_command(args: argparse.Namespace) -> dict[str, Any]:
    settings = _effective_settings(args)
    if args.command == "audit-evaluation":
        return audit_evaluation(args, settings)
    store = ABStore(settings.db_path)

    if args.command == "create-demo":
        client = _client(settings)
        pair = resolve_current_pair(client, settings)
        config = build_experiment_config(
            experiment_id=args.experiment_id,
            experiment_type="demonstration",
            model_name=pair["model_name"],
            production_version=pair["production_version"],
            candidate_version=pair["candidate_version"],
            production_run_id=pair["production_run_id"],
            candidate_run_id=pair["candidate_run_id"],
            production_sha256=pair["production_sha256"],
            candidate_sha256=pair["candidate_sha256"],
            data_fingerprint=pair["data_fingerprint"],
            training_fingerprint=pair["training_fingerprint"],
            schema_version=pair["schema_version"],
            positive_class=pair["positive_class"],
            threshold_a=pair["threshold_a"],
            threshold_b=pair["threshold_b"],
            traffic_weight_a=args.weight_a,
            traffic_weight_b=args.weight_b,
            assignment_seed=args.seed,
            assignment_algorithm=settings.assignment_algorithm,
            config_version=args.config_version,
        )
        stored, reused = store.create_experiment(config)
        return {"status": "reused" if reused else "created", "experiment": stored.public_document()}

    if args.command == "create-evaluation":
        root = args.root.resolve()
        protocol = load_evaluation_protocol(root, args.protocol)
        if args.experiment_id and args.experiment_id != protocol.experiment_id:
            raise EvaluationError(
                f"Evaluation experiment_id must match protocol ({protocol.experiment_id!r})"
            )
        target_db = settings.db_path if args.db_path is not None else protocol.db_path
        eval_store = ABStore(target_db)
        for item in eval_store.list_experiments():
            if item.config.experiment_type != "evaluation":
                raise EvaluationError(
                    "Evaluation SQLite database cannot mix demonstration experiments"
                )
        client = _client(settings)
        resolve_current_pair(client, settings)
        config = protocol.to_experiment_config()
        stored, reused = eval_store.create_experiment(config)
        verify_experiment_against_protocol(stored, protocol, client=client)
        return {
            "status": "reused" if reused else "created",
            "db_path": str(target_db),
            "protocol_sha256": protocol.file_sha256,
            "experiment": stored.public_document(),
        }

    if args.command == "show":
        valid_id = validate_experiment_id(args.experiment_id)
        return {"status": "ok", "experiment": store.get_experiment(valid_id).public_document()}

    if args.command == "set-traffic":
        valid_id = validate_experiment_id(args.experiment_id)
        updated, reused = store.set_traffic_weights(valid_id, args.weight_a, args.weight_b)
        return {
            "status": "reused" if reused else "updated",
            "experiment": updated.public_document(),
        }

    if args.command == "traffic-history":
        valid_id = validate_experiment_id(args.experiment_id)
        return {"status": "ok", "history": store.traffic_history(valid_id)}

    if args.command == "export-inputs":
        valid_id = validate_experiment_id(args.experiment_id)
        path = (args.root / args.output).resolve()
        return {"status": "exported", "summary": store.export_inputs(valid_id, path)}

    if args.command == "activate":
        valid_id = validate_experiment_id(args.experiment_id)
        stored = store.get_experiment(valid_id)
        client = _client(settings)
        if stored.config.experiment_type == "evaluation":
            protocol = load_evaluation_protocol(
                args.root.resolve(), getattr(args, "protocol", None)
            )
            verify_experiment_against_protocol(stored, protocol, client=client)
        load_verified_bundle(client, stored.config)
        updated, reused = store.set_status(valid_id, "active")
        return {
            "status": "reused" if reused else "activated",
            "experiment": updated.public_document(),
        }

    if args.command == "close":
        valid_id = validate_experiment_id(args.experiment_id)
        updated, reused = store.set_status(valid_id, "closed")
        return {"status": "reused" if reused else "closed", "experiment": updated.public_document()}

    if args.command == "status":
        if args.experiment_id:
            valid_id = validate_experiment_id(args.experiment_id)
            return {"status": "ok", "stats": store.stats(valid_id)}
        return {
            "status": "ok",
            "experiments": [item.public_document() for item in store.list_experiments()],
        }

    if args.command == "export":
        valid_id = validate_experiment_id(args.experiment_id)
        out_dir = (
            args.output_dir
            if args.output_dir.is_absolute()
            else (args.root.resolve() / args.output_dir).resolve()
        )
        exported = store.export_experiment(valid_id, out_dir)
        return {"status": "exported", "output_dir": str(out_dir), "summary": exported}

    if args.command == "evaluation-draft":
        client = _client(settings)
        pair = resolve_current_pair(client, settings)
        draft = build_stage9_evaluation_draft(
            settings,
            production_run_id=pair["production_run_id"],
            candidate_run_id=pair["candidate_run_id"],
            production_sha256=pair["production_sha256"],
            candidate_sha256=pair["candidate_sha256"],
            training_fingerprint=pair["training_fingerprint"],
        )
        if args.output:
            out_path = (
                args.output
                if args.output.is_absolute()
                else (args.root.resolve() / args.output).resolve()
            )
            write_atomic(out_path, json_bytes(draft))
        return {"status": "ok", "draft": draft}

    if args.command == "log-demo-mlflow":
        valid_id = validate_experiment_id(args.experiment_id)
        experiment = store.get_experiment(valid_id)
        if experiment.config.experiment_type != "demonstration":
            raise ExperimentConflictError("Only demonstration traffic can be logged to demo MLflow")
        summary = store.stats(valid_id)
        client = _client(settings)
        mlflow_exp = mlflow.set_experiment(settings.demo_mlflow_experiment)
        with mlflow.start_run(
            experiment_id=mlflow_exp.experiment_id,
            run_name=f"demo-{valid_id}",
            tags={
                "artifact_role": "ab_router_demo",
                "experiment_id": valid_id,
                "config_fingerprint": experiment.config.config_fingerprint,
                "production_version": experiment.config.production_version,
                "candidate_version": experiment.config.candidate_version,
            },
        ) as run:
            mlflow.log_params(
                {
                    "traffic_weight_a": experiment.config.traffic_weight_a,
                    "traffic_weight_b": experiment.config.traffic_weight_b,
                    "assignment_seed": experiment.config.assignment_seed,
                    "assignment_algorithm": experiment.config.assignment_algorithm,
                }
            )
            mlflow.log_metrics(
                {
                    "successful_predictions": float(summary["successful_predictions"]),
                    "failed_requests": float(summary["failed_requests"]),
                    "group_a_count": float(summary["groups"]["A"]),
                    "group_b_count": float(summary["groups"]["B"]),
                    **(
                        {"latency_p50_ms": float(summary["latency_ms"]["p50_ms"])}
                        if summary["latency_ms"]["p50_ms"] is not None
                        else {}
                    ),
                    **(
                        {"latency_p95_ms": float(summary["latency_ms"]["p95_ms"])}
                        if summary["latency_ms"]["p95_ms"] is not None
                        else {}
                    ),
                }
            )
            if args.summary_path:
                mlflow.log_artifact(str(args.summary_path), "demo_summary")
        return {
            "status": "logged",
            "mlflow_experiment": settings.demo_mlflow_experiment,
            "mlflow_run_id": run.info.run_id,
        }

    if args.command == "run-evaluation-replay":
        root = args.root.resolve()
        protocol = load_evaluation_protocol(root, args.protocol)
        target_db = settings.db_path if args.db_path is not None else protocol.db_path
        eval_store = ABStore(target_db)
        features_df = load_and_verify_holdout_features(root, protocol)
        base_url = args.base_url or f"http://{settings.host}:{settings.port}"
        summary = run_http_replay(
            base_url=base_url,
            protocol=protocol,
            features_df=features_df,
            store=eval_store,
            workers=args.workers,
            timeout=args.timeout,
            max_retries=args.max_retries,
            resume=not args.no_resume,
        )
        out_dir = (
            args.output_dir if args.output_dir.is_absolute() else (root / args.output_dir).resolve()
        )
        write_atomic(out_dir / "replay_summary.json", json_bytes(summary))
        return {"status": "completed", "replay": summary}

    if args.command == "analyze-evaluation":
        root = args.root.resolve()
        protocol = load_evaluation_protocol(root, args.protocol)
        target_db = settings.db_path if args.db_path is not None else protocol.db_path
        eval_store = ABStore(target_db)
        evidence_dir = (
            args.evidence_dir
            if args.evidence_dir.is_absolute()
            else (root / args.evidence_dir).resolve()
        )
        figures_dir = (
            args.figures_dir
            if args.figures_dir.is_absolute()
            else (root / args.figures_dir).resolve()
        )
        if args.close_if_complete:
            cur = eval_store.get_experiment(protocol.experiment_id)
            if cur.status == "active":
                st = eval_store.stats(protocol.experiment_id)
                if int(st["successful_predictions"]) == protocol.sample_size:
                    eval_store.set_status(protocol.experiment_id, "closed")
        analysis = run_offline_evaluation_analysis(
            root=root,
            protocol=protocol,
            store=eval_store,
            evidence_dir=evidence_dir,
            figures_dir=figures_dir,
        )
        return {"status": "analyzed", **analysis}

    if args.command == "apply-evaluation-release":
        root = args.root.resolve()
        protocol_path = args.protocol or (root / "config/ab_evaluation.json")
        protocol = load_evaluation_protocol(root, protocol_path)
        target_db = settings.db_path if args.db_path is not None else protocol.db_path
        eval_store = ABStore(target_db)
        evidence_dir = (
            args.evidence_dir
            if args.evidence_dir.is_absolute()
            else (root / args.evidence_dir).resolve()
        )
        figures_dir = (
            args.figures_dir
            if args.figures_dir.is_absolute()
            else (root / args.figures_dir).resolve()
        )
        decision = json.loads((evidence_dir / "release_decision.json").read_bytes())
        integrity = json.loads((evidence_dir / "integrity_checks.json").read_bytes())
        traffic = json.loads((evidence_dir / "traffic_distribution.json").read_bytes())
        srm = json.loads((evidence_dir / "srm_test.json").read_bytes())
        metrics_summary = json.loads((evidence_dir / "metrics.json").read_bytes())
        stat_tests = json.loads((evidence_dir / "statistical_tests.json").read_bytes())
        replay_summary = json.loads((evidence_dir / "replay_summary.json").read_bytes())
        example_features = json.loads((root / "config/baseline-example.json").read_bytes())

        client = _client(settings)
        outcome = apply_release_decision(
            root=root,
            client=client,
            protocol=protocol,
            evidence_dir=evidence_dir,
            protocol_path=protocol_path,
            release_decision=decision,
            store=eval_store,
            operation_id=args.operation_id,
            example_features=example_features,
            recompute_stats=True,
            expected_protocol_sha256=args.expected_protocol_sha256,
        )
        tracking = log_evaluation_to_mlflow(
            tracking_uri=settings.tracking_uri,
            protocol=protocol,
            evidence_dir=evidence_dir,
            figures_dir=figures_dir,
            replay_summary=replay_summary,
            integrity=integrity,
            traffic=traffic,
            srm=srm,
            metrics_summary=metrics_summary,
            perm_result=stat_tests["primary_permutation_test"],
            boot_result=stat_tests["cluster_bootstrap"],
            secondary_tests=stat_tests["secondary_tests"],
            release_decision=decision,
            registry_outcome=outcome,
        )
        write_atomic(evidence_dir / "tracking.json", json_bytes(tracking))
        return {"status": "completed", "registry_outcome": outcome, "tracking": tracking}

    raise ValueError(f"Unsupported command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    sub = parser.add_subparsers(dest="command", required=True)

    c_demo = sub.add_parser("create-demo")
    c_demo.add_argument("--experiment-id", required=True)
    c_demo.add_argument("--weight-a", type=int, required=True)
    c_demo.add_argument("--weight-b", type=int, required=True)
    c_demo.add_argument("--seed", type=int, default=42)
    c_demo.add_argument("--config-version", type=int, default=1)

    c_eval = sub.add_parser("create-evaluation")
    c_eval.add_argument("--protocol", type=Path, default=None)
    c_eval.add_argument("--experiment-id", default=None)

    c_show = sub.add_parser("show")
    c_show.add_argument("--experiment-id", required=True)

    c_act = sub.add_parser("activate")
    c_act.add_argument("--experiment-id", required=True)
    c_act.add_argument("--protocol", type=Path, default=None)

    c_close = sub.add_parser("close")
    c_close.add_argument("--experiment-id", required=True)

    c_status = sub.add_parser("status")
    c_status.add_argument("--experiment-id", default=None)

    c_exp = sub.add_parser("export")
    c_exp.add_argument("--experiment-id", required=True)
    c_exp.add_argument("--output-dir", type=Path, required=True)

    c_traffic = sub.add_parser("set-traffic")
    c_traffic.add_argument("--experiment-id", required=True)
    c_traffic.add_argument("--weight-a", type=int, required=True)
    c_traffic.add_argument("--weight-b", type=int, required=True)

    c_history = sub.add_parser("traffic-history")
    c_history.add_argument("--experiment-id", required=True)

    c_inputs = sub.add_parser("export-inputs")
    c_inputs.add_argument("--experiment-id", required=True)
    c_inputs.add_argument("--output", required=True, type=Path)

    c_draft = sub.add_parser("evaluation-draft")
    c_draft.add_argument("--output", type=Path, default=None)

    c_log = sub.add_parser("log-demo-mlflow")
    c_log.add_argument("--experiment-id", required=True)
    c_log.add_argument("--summary-path", type=Path, default=None)

    c_rep = sub.add_parser("run-evaluation-replay")
    c_rep.add_argument("--protocol", type=Path, default=None)
    c_rep.add_argument("--base-url", default=None)
    c_rep.add_argument("--workers", type=int, default=4)
    c_rep.add_argument("--timeout", type=float, default=15.0)
    c_rep.add_argument("--max-retries", type=int, default=2)
    c_rep.add_argument("--no-resume", action="store_true")
    c_rep.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/ab/evaluation/ab-eval-stage9-50-50"),
    )

    c_ana = sub.add_parser("analyze-evaluation")
    c_ana.add_argument("--protocol", type=Path, default=None)
    c_ana.add_argument("--close-if-complete", action="store_true")
    c_ana.add_argument(
        "--evidence-dir",
        type=Path,
        default=Path("reports/ab/evaluation/ab-eval-stage9-50-50"),
    )
    c_ana.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures/ab/evaluation"),
    )

    c_rel = sub.add_parser("apply-evaluation-release")
    c_rel.add_argument("--protocol", type=Path, default=None)
    c_rel.add_argument(
        "--expected-protocol-sha256", help="Trusted SHA-256 of the approved protocol"
    )
    c_rel.add_argument("--operation-id", default="stage9-ab-eval-release")
    c_rel.add_argument(
        "--evidence-dir",
        type=Path,
        default=Path("reports/ab/evaluation/ab-eval-stage9-50-50"),
    )
    c_rel.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures/ab/evaluation"),
    )

    c_aud = sub.add_parser("audit-evaluation")
    c_aud.add_argument("--protocol", type=Path, default=None)
    c_aud.add_argument(
        "--expected-protocol-sha256", help="Trusted SHA-256 of the approved protocol"
    )
    c_aud.add_argument(
        "--evidence-dir",
        type=Path,
        default=Path("reports/ab/evaluation/ab-eval-stage9-50-50"),
    )
    c_aud.add_argument("--offline-only", action="store_true")
    c_aud.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        output = run_command(args)
        print(json.dumps(output, ensure_ascii=True, allow_nan=False))
        return 0
    except (
        ABConfigError,
        EvaluationError,
        ReplayError,
        RegistryError,
        ModelUnavailableError,
        ExperimentConflictError,
        ExperimentNotFoundError,
        StoreError,
        OSError,
        ValueError,
    ) as exc:
        print(json.dumps({"status": "failed", "reason": str(exc)}, ensure_ascii=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
