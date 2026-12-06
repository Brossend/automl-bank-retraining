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
from src.ab_models import ModelUnavailableError, load_verified_bundle, resolve_current_pair
from src.ab_store import ABStore, ExperimentConflictError, ExperimentNotFoundError
from src.download_data import write_atomic
from src.prepare_data import json_bytes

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


def run_command(args: argparse.Namespace) -> dict[str, Any]:
    settings = _effective_settings(args)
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

    if args.command == "show":
        valid_id = validate_experiment_id(args.experiment_id)
        return {"status": "ok", "experiment": store.get_experiment(valid_id).public_document()}

    if args.command == "activate":
        valid_id = validate_experiment_id(args.experiment_id)
        stored = store.get_experiment(valid_id)
        if stored.config.experiment_type == "evaluation":
            raise ExperimentConflictError(
                "Evaluation experiments cannot be activated before Stage 9 "
                "statistical protocol approval"
            )
        client = _client(settings)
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

    c_show = sub.add_parser("show")
    c_show.add_argument("--experiment-id", required=True)

    c_act = sub.add_parser("activate")
    c_act.add_argument("--experiment-id", required=True)

    c_close = sub.add_parser("close")
    c_close.add_argument("--experiment-id", required=True)

    c_status = sub.add_parser("status")
    c_status.add_argument("--experiment-id", default=None)

    c_exp = sub.add_parser("export")
    c_exp.add_argument("--experiment-id", required=True)
    c_exp.add_argument("--output-dir", type=Path, required=True)

    c_draft = sub.add_parser("evaluation-draft")
    c_draft.add_argument("--output", type=Path, default=None)

    c_log = sub.add_parser("log-demo-mlflow")
    c_log.add_argument("--experiment-id", required=True)
    c_log.add_argument("--summary-path", type=Path, default=None)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        output = run_command(args)
        print(json.dumps(output, ensure_ascii=True, allow_nan=False))
        return 0
    except (
        ABConfigError,
        ModelUnavailableError,
        ExperimentConflictError,
        ExperimentNotFoundError,
        OSError,
        ValueError,
    ) as exc:
        print(json.dumps({"status": "failed", "reason": str(exc)}, ensure_ascii=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
