"""Выполнение одного защищённого цикла переобучения модели B."""

import argparse
import json
import logging
import os
import platform
import re
import subprocess
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import mlflow
from filelock import FileLock
from mlflow import MlflowClient
from mlflow.models import infer_signature
from threadpoolctl import threadpool_limits

from src.baseline import assert_predictions, feature_frame
from src.candidate import (
    VALIDATION_SHA,
    compare_with_production,
    production_snapshot,
    staging_decision,
)
from src.candidate_figures import candidate_figures
from src.download_data import sha256, write_atomic
from src.inference import LOCAL_TRACKING_URI, predict
from src.integrity import IntegrityError, fingerprint
from src.prepare_data import csv_bytes, json_bytes
from src.registry import tracking_checksum
from src.retraining_data import load_training_data
from src.retraining_trigger import Trigger, verify_trigger
from src.schema import prediction_frame

if TYPE_CHECKING:
    from src.automl import AutoMLConfig, AutoMLResult

LOGGER = logging.getLogger(__name__)
REPORTS = Path("reports/retraining")
MODELS = Path("models/candidates")
FIGURES = Path("reports/figures/retraining")
LIBRARIES = (
    "pycaret",
    "mlflow",
    "scikit-learn",
    "pandas",
    "numpy",
    "scipy",
    "imbalanced-learn",
    "joblib",
    "lightgbm",
    "category-encoders",
    "cloudpickle",
)
COMBINED = {"rows": 21082, "no": 18737, "yes": 2345}


def git_provenance(root: Path) -> dict[str, str]:
    sha = os.environ.get("GIT_SHA", "").strip()
    if not sha:
        try:
            sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (subprocess.SubprocessError, OSError):
            sha = "nogit"
    hashes = {path.name: sha256(path.read_bytes()) for path in sorted((root / "src").glob("*.py"))}
    return {"git_sha": sha, "code_fingerprint": fingerprint(hashes)}


def comparison_runs(
    client: MlflowClient, experiment: str, attempt_id: str, result: "AutoMLResult"
) -> dict[str, str]:
    runs = client.search_runs([experiment], filter_string=f"tags.attempt_id = '{attempt_id}'")
    if not runs or any(run.info.status != "FINISHED" for run in runs):
        raise IntegrityError("PyCaret left unfinished MLflow runs")
    names = {row.Model: row.algorithm for row in result.leaderboard.itertuples()}
    observed = {}
    for run in runs:
        if run.data.tags.get("artifact_role") != "comparison":
            continue
        name = run.data.tags.get("mlflow.runName", "")
        if not run.data.params or not {"F1", "Accuracy", "AUC"} <= run.data.metrics.keys():
            raise IntegrityError(
                f"Missing automatically logged parameters or CV metrics for {name}"
            )
        algorithm = names.get(name)
        if algorithm is None or algorithm in observed:
            raise IntegrityError(f"Unexpected or repeated PyCaret comparison run {name}")
        score = result.leaderboard.loc[result.leaderboard["algorithm"].eq(algorithm), "F1"].iat[0]
        if abs(run.data.metrics["F1"] - score) > 1e-10:
            raise IntegrityError(f"MLflow CV F1 differs from leaderboard for {name}")
        client.set_tag(run.info.run_id, "algorithm", algorithm)
        observed[algorithm] = run.info.run_id
    if set(observed) != set(names.values()):
        raise IntegrityError("Not all requested algorithms logged comparison results")
    return observed


def assert_cycle_artifacts(root: Path, receipt: dict[str, Any], args: argparse.Namespace) -> None:
    roots = tuple(
        (root / base / args.retraining_id).resolve() for base in (REPORTS, MODELS, FIGURES)
    )
    files = receipt.get("artifacts")
    if not isinstance(files, dict) or not files:
        raise IntegrityError("Completed cycle has no artifact manifest")
    expected_names = {
        "training_manifest.json",
        "automl_config.json",
        "leaderboard.csv",
        "cv_results.csv",
        "candidate_metadata.json",
        "best_model.pkl",
        "validation_metrics.json",
        "model_comparison.json",
        "staging_decision.json",
        "tracking.json",
        "production_snapshot.json",
        "internal_holdout.json",
        "leaderboard_f1.png",
        "validation_comparison.png",
        "candidate_confusion_matrix.png",
        "roc.png",
        "precision_recall.png",
    }
    if not expected_names <= {Path(name).name for name in files}:
        raise IntegrityError("Completed cycle is missing required artifact checksums")
    for name, digest in files.items():
        path = (root / name).resolve()
        if not any(directory in path.parents for directory in roots):
            raise IntegrityError("Artifact receipt points outside the retraining cycle")
        if not path.is_file() or sha256(path.read_bytes()) != digest:
            raise IntegrityError(f"Completed cycle artifact is missing or damaged: {name}")
    serving = receipt["serving"]
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    run_id = serving["serving_run_id"]
    run = client.get_run(run_id)
    uri = f"runs:/{run_id}/serving_model"
    if (
        run.info.status != "FINISHED"
        or run.data.tags.get("retraining_id") != args.retraining_id
        or run.data.tags.get("attempt_id") != receipt["attempt_id"]
        or run.data.tags.get("check_id") != receipt["check_id"]
        or run.data.tags.get("training_fingerprint") != receipt["training_fingerprint"]
        or uri != serving["model_uri"]
    ):
        raise IntegrityError("Completed cycle has an invalid MLflow serving run")
    paths = {item.path for item in client.list_artifacts(run_id, "serving_model")}
    if not {"serving_model/MLmodel", "serving_model/model.pkl"} <= paths:
        raise IntegrityError("Completed cycle serving artifact is unavailable")
    if tracking_checksum(f"{uri}/model.pkl") != serving["mlflow_model_sha256"]:
        raise IntegrityError("Completed cycle MLflow model SHA-256 mismatch")


def save_json(path: Path, payload: object) -> None:
    write_atomic(path, json_bytes(payload))


def train_cycle(
    root: Path,
    args: argparse.Namespace,
    trigger: Trigger,
    configuration: "AutoMLConfig",
    identity: dict[str, Any],
    attempt: str,
) -> dict[str, Any]:
    from src.automl import EXPERIMENT, run_automl

    reports = root / REPORTS / args.retraining_id / attempt
    figures = root / FIGURES / args.retraining_id / attempt
    checkpoint = root / MODELS / args.retraining_id / attempt / "best_model.pkl"
    data = load_training_data(root, args.scenario, trigger)
    if data.document["combined"] != COMBINED:
        raise IntegrityError("Unexpected training rows or class distribution")
    versions = {name: version(name) for name in LIBRARIES}
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_registry_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri, registry_uri=args.tracking_uri)
    before = production_snapshot(client, trigger.manifest)
    tags = {
        "retraining_id": args.retraining_id,
        "attempt_id": attempt,
        "check_id": trigger.expected_check_id,
        "scenario": args.scenario,
        "training_fingerprint": data.training_fingerprint,
        "data_fingerprint": trigger.manifest.fingerprint,
        "reference_fingerprint": str(trigger.decision["reference_fingerprint"]),
        "current_window_fingerprint": trigger.current.fingerprint,
        "git_sha": identity["git_sha"],
        "code_fingerprint": identity["code_fingerprint"],
    }
    LOGGER.info("Starting fixed PyCaret comparison for %s", args.retraining_id)
    with threadpool_limits(limits=1):
        search = run_automl(data.frame, configuration, tags, checkpoint, reports / "pycaret.log")
        LOGGER.info("PyCaret selected %s on grouped CV", search.selected)
        validation, evaluation = compare_with_production(
            root,
            search.reloaded,
            trigger.manifest,
            data.frame,
            configuration.threshold,
            before["version"],
        )
        if production_snapshot(client, trigger.manifest) != before:
            raise IntegrityError("Production changed during training; admission is stale")
        features = feature_frame(validation)
        assert_predictions(search.finalized, search.reloaded, features, configuration.threshold)

        sample = json.loads((root / "config/baseline-example.json").read_bytes())
        example = prediction_frame(sample)
        prediction = predict(search.reloaded, sample, configuration.threshold)
        signature = infer_signature(example, search.reloaded.predict(example))
        experiment = client.get_experiment_by_name(EXPERIMENT)
        if experiment is None:
            raise IntegrityError("PyCaret tracking experiment is missing")
        comparisons = comparison_runs(client, experiment.experiment_id, attempt, search)
        model_sha = sha256(checkpoint.read_bytes())
        metadata = {
            "algorithm": search.selected,
            "parameters": search.parameters,
            "model_sha256": model_sha,
            "git_sha": identity["git_sha"],
            "code_fingerprint": identity["code_fingerprint"],
            "python": platform.python_version(),
            "versions": versions,
            "threshold": configuration.threshold,
            "training_fingerprint": data.training_fingerprint,
            "training_seconds": search.training_seconds,
            "example_prediction": prediction,
        }
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name=f"B serving ({search.selected})",
            tags={**tags, "artifact_role": "serving", "algorithm": search.selected},
        ) as run:
            run_id = run.info.run_id
            exported = mlflow.sklearn.log_model(
                search.reloaded,
                "serving_model",
                signature=signature,
                input_example=example,
                pip_requirements=[f"{name}=={value}" for name, value in versions.items()],
            )
            serving = mlflow.sklearn.load_model(exported.model_uri)
            assert_predictions(search.reloaded, serving, features, configuration.threshold)
            if predict(serving, sample, configuration.threshold) != prediction:
                raise IntegrityError("Serving model violates the common prediction contract")
            tracking = {
                "experiment_id": experiment.experiment_id,
                "comparison_run_ids": comparisons,
                "serving_run_id": run_id,
                "model_uri": exported.model_uri,
                "mlflow_model_sha256": tracking_checksum(f"{exported.model_uri}/model.pkl"),
            }
            decision = {
                **staging_decision(
                    evaluation,
                    configuration.roc_auc_tolerance,
                    {
                        "serving_artifact_loads": True,
                        "inference_contract": True,
                        "reproducible_predictions_on_validation": True,
                        "verified_inputs": True,
                    },
                ),
                "baseline_version": before["version"],
                "baseline_run_id": before["run_id"],
                "candidate_run_id": run_id,
                "data_fingerprint": trigger.manifest.fingerprint,
                "training_fingerprint": data.training_fingerprint,
                "validation_sha256": trigger.manifest.files[VALIDATION_SHA],
                "configured_thresholds": {
                    "prediction": configuration.threshold,
                    "max_roc_auc_loss": configuration.roc_auc_tolerance,
                    "min_f1_delta": 0.0,
                },
                "baseline_metrics": evaluation.baseline.document(),
                "candidate_metrics": evaluation.candidate.document(),
            }
            saved = {
                "training_manifest.json": {
                    **data.document,
                    **identity,
                    "internal_split": search.split,
                },
                "automl_config.json": configuration.document(),
                "candidate_metadata.json": metadata,
                "validation_metrics.json": evaluation.document(),
                "model_comparison.json": evaluation.document(),
                "staging_decision.json": decision,
                "internal_holdout.json": search.holdout.document(),
                "tracking.json": tracking,
            }
            for name, value in saved.items():
                save_json(reports / name, value)
            write_atomic(reports / "leaderboard.csv", csv_bytes(search.leaderboard))
            write_atomic(reports / "cv_results.csv", csv_bytes(search.cv_results))
            for name, content in candidate_figures(
                search.leaderboard, evaluation, validation["y"]
            ).items():
                write_atomic(figures / name, content)
            for path in sorted(reports.iterdir()):
                if path.name != "pycaret.log":
                    mlflow.log_artifact(str(path), "evaluation")
            mlflow.log_artifacts(str(figures), "figures")
            mlflow.log_params(
                {
                    "algorithm": search.selected,
                    "training_seconds": search.training_seconds,
                    "threshold": configuration.threshold,
                    "training_rows": len(data.frame),
                    "validation_rows": len(validation),
                    "balance": configuration.balance,
                    "cv": json.dumps(configuration.cv_settings()),
                    "git_sha": identity["git_sha"],
                    "code_fingerprint": identity["code_fingerprint"],
                    "reference_fingerprint": trigger.decision["reference_fingerprint"],
                    "current_window_fingerprint": trigger.current.fingerprint,
                    "max_psi": trigger.decision["max_psi"],
                    "drifted_features": json.dumps(trigger.decision["drifted_features"]),
                    **{f"model_{name}": value for name, value in search.parameters.items()},
                    **{f"version_{name}": value for name, value in versions.items()},
                }
            )
            mlflow.log_metrics(
                {
                    f"{label}_{name}": value
                    for label, source in (("a", evaluation.baseline), ("b", evaluation.candidate))
                    for name, value in source.scores.items()
                    if value is not None
                }
            )
        if mlflow.active_run() is not None or client.get_run(run_id).info.status != "FINISHED":
            raise IntegrityError("Unclosed serving run")
    if production_snapshot(client, trigger.manifest) != before:
        raise IntegrityError("Production state changed during candidate training")
    save_json(reports / "production_snapshot.json", before)
    paths = [checkpoint, *sorted(reports.iterdir()), *sorted(figures.iterdir())]
    return {
        "status": "completed",
        "retraining_id": args.retraining_id,
        "attempt_id": attempt,
        "check_id": trigger.expected_check_id,
        "identity": identity,
        "eligible_for_staging": decision["eligible_for_staging"],
        "serving": tracking,
        "artifacts": {
            path.relative_to(root).as_posix(): sha256(path.read_bytes()) for path in paths
        },
        "reports": reports.relative_to(root).as_posix(),
    }


def execute(args: argparse.Namespace) -> dict[str, Any]:
    for value in (args.retraining_id, args.expected_check_id):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", value):
            raise ValueError("Invalid retraining_id or expected check_id")
    root = args.project_root.resolve()
    result_path = root / REPORTS / args.retraining_id / "execution_result.json"
    receipt = result_path.with_name("completed.json")
    lock = root / ".runtime/retraining" / f"{args.retraining_id}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=2):
        state = {
            "status": "running",
            "check_id": args.expected_check_id,
            "retraining_id": args.retraining_id,
            "scenario": args.scenario,
        }
        save_json(result_path, state)
        try:
            trigger = verify_trigger(
                root,
                args.scenario,
                args.expected_check_id,
                getattr(args, "decision_file", None),
            )
            if not trigger.decision["retraining_required"]:
                if receipt.exists():
                    raise IntegrityError(
                        "Retraining ID already belongs to a completed training cycle"
                    )
                result = {**state, "status": "skipped", "reason": "no_drift"}
            else:
                if args.scenario != "contact_drift":
                    raise IntegrityError("Only contact_drift is approved as retraining data")
                from src.automl import read_automl_config

                config_path = (root / args.configuration).resolve()
                if (root / "data/holdout").resolve() in config_path.parents:
                    raise IntegrityError("Holdout cannot be used as an AutoML configuration")
                configuration = read_automl_config(config_path)
                stable_inputs = {
                    "configuration_fingerprint": fingerprint(configuration.document()),
                    "trigger_fingerprint": fingerprint(trigger.decision),
                    "expected_check_id": args.expected_check_id,
                    "tracking_uri": args.tracking_uri,
                }
                if receipt.exists():
                    result = json.loads(receipt.read_bytes())
                    if (
                        result["status"] != "completed"
                        or any(
                            result["identity"].get(key) != value
                            for key, value in stable_inputs.items()
                        )
                        or result["retraining_id"] != args.retraining_id
                        or result["check_id"] != args.expected_check_id
                    ):
                        raise IntegrityError("Completed retraining ID belongs to different inputs")
                    # Recompute the labelled input fingerprint before trusting a prior result.
                    current = load_training_data(root, args.scenario, trigger)
                    if result["training_fingerprint"] != current.training_fingerprint:
                        raise IntegrityError("Completed retraining ID uses different labelled data")
                    assert_cycle_artifacts(root, result, args)
                    result = {**result, "reused": True}
                else:
                    identity = {**git_provenance(root), **stable_inputs}
                    result = train_cycle(root, args, trigger, configuration, identity, uuid4().hex)
                    summary_path = root / result["reports"] / "training_manifest.json"
                    training_hash = json.loads(summary_path.read_bytes())["training_fingerprint"]
                    result = {**result, "training_fingerprint": training_hash, "reused": False}
                    save_json(receipt, result)
            save_json(result_path, result)
            return result
        except Exception as exc:
            save_json(result_path, {**state, "status": "failed", "reason": str(exc)})
            raise


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--expected-check-id", required=True)
    parser.add_argument("--retraining-id", required=True)
    parser.add_argument("--configuration", type=Path, default=Path("config/automl.json"))
    parser.add_argument(
        "--decision-file",
        type=Path,
        default=None,
        help="Optional run-isolated monitoring decision.json path",
    )
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        result = execute(args)
        print(json.dumps({key: value for key, value in result.items() if key != "artifacts"}))
    except Exception as exc:
        LOGGER.exception("Candidate cycle failed")
        parser.exit(1, f"Retraining failed: {exc}\n")


if __name__ == "__main__":
    main()
