"""Проверка исторического цикла и serving-артефакта перед регистрацией."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from src.baseline import assert_predictions, feature_frame
from src.candidate import (
    VALIDATION_SHA,
    Evaluation,
    evaluate_models,
    production_snapshot,
    staging_decision,
)
from src.config import PROCESSED_DIR, SCHEMA_VERSION
from src.data import load_development_window
from src.download_data import sha256
from src.drift_scenarios import POOL_CSV
from src.inference import predict
from src.integrity import DataManifest, fingerprint
from src.registry import (
    ALIAS,
    MODEL_NAME,
    RegistryError,
    load_registered_pipeline,
    tracking_checksum,
    validate_signature,
)
from src.retraining_data import FINGERPRINT_FIELDS, STRATEGY

THRESHOLDS = {"prediction": 0.5, "max_roc_auc_loss": 0.02, "min_f1_delta": 0.0}
PREREQUISITES = {
    "serving_artifact_loads": True,
    "inference_contract": True,
    "reproducible_predictions_on_validation": True,
    "verified_inputs": True,
}


class AdmissionRejected(RegistryError):
    """Завершённый кандидат не соответствует критериям допуска."""


@dataclass(frozen=True)
class Receipt:
    retraining_id: str
    attempt_id: str
    check_id: str
    run_id: str
    serving_uri: str
    serving_sha: str
    experiment_id: str
    local_model: Path
    tags: dict[str, str]
    baseline: dict[str, Any]
    decision: dict[str, Any]
    git_sha: str
    code_fingerprint: str


@dataclass(frozen=True)
class ReviewedCandidate:
    receipt: Receipt
    artifact_source: str
    baseline: Pipeline
    serving: Pipeline
    features: pd.DataFrame
    evaluation: Evaluation
    example: dict[str, object]


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise RegistryError(f"Expected JSON object in {path.name}")
    return dict(value)


def cycle_path(root: Path, path: Path) -> Path:
    actual = (root / path).resolve()
    if not actual.is_relative_to(root.resolve()) or actual != root.resolve() / path:
        raise RegistryError(f"Path escapes the approved cycle directory: {path}")
    return actual


def read_receipt(root: Path, retraining_id: str, manifest: DataManifest) -> Receipt:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", retraining_id):
        raise RegistryError("Invalid retraining_id")
    cycle = Path("reports/retraining") / retraining_id
    try:
        completed = load_object(cycle_path(root, cycle / "completed.json"))
        current = load_object(cycle_path(root, cycle / "execution_result.json"))
        if (
            completed.get("status") != "completed"
            or current.get("status") != "completed"
            or {**current, "reused": False} != {**completed, "reused": False}
            or completed.get("retraining_id") != retraining_id
        ):
            raise RegistryError("Retraining execution and completed receipt do not match")
        attempt = completed["attempt_id"]
        check_id = completed["check_id"]
        identity = completed["identity"]
        if (
            not re.fullmatch(r"[0-9a-f]{32}", attempt)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", check_id)
            or identity["expected_check_id"] != check_id
        ):
            raise RegistryError("Invalid attempt_id or check_id in the completed cycle")
        reports = cycle / attempt
        model = Path("models/candidates") / retraining_id / attempt / "best_model.pkl"
        if completed["reports"] != reports.as_posix():
            raise RegistryError("Unexpected attempt directory in receipt")
        digests = completed["artifacts"]
        required = (
            "training_manifest.json",
            "candidate_metadata.json",
            "staging_decision.json",
            "tracking.json",
            "production_snapshot.json",
            "automl_config.json",
        )
        for path in (model, *(reports / name for name in required)):
            if sha256(cycle_path(root, path).read_bytes()) != digests[path.as_posix()]:
                raise RegistryError(f"Receipt SHA-256 mismatch: {path.name}")
        training, meta, decision, tracking, baseline, config = (
            load_object(cycle_path(root, reports / name)) for name in required
        )
        training_digest = completed["training_fingerprint"]
        if (
            training_digest != fingerprint({key: training[key] for key in FINGERPRINT_FIELDS})
            or training["strategy"] != STRATEGY
            or training["disjoint_by_row_and_group"] is not True
            or training["historical_sha256"]
            != manifest.files[(PROCESSED_DIR / "historical_train.csv").as_posix()]
            or training["new_data_pool_sha256"] != manifest.files[POOL_CSV]
            or any(
                doc["training_fingerprint"] != training_digest for doc in (training, meta, decision)
            )
            or any(doc["data_fingerprint"] != manifest.fingerprint for doc in (training, decision))
            or decision["validation_sha256"] != manifest.files[VALIDATION_SHA]
            or any(training.get(key) != value for key, value in identity.items())
            or fingerprint(config) != identity["configuration_fingerprint"]
            or meta["git_sha"] != identity["git_sha"]
            or meta["code_fingerprint"] != identity["code_fingerprint"]
            or meta["model_sha256"] != digests[model.as_posix()]
            or config["threshold"] != meta["threshold"]
            or meta["threshold"] != 0.5
            or meta["algorithm"] not in config["include"]
        ):
            raise RegistryError(
                "Incompatible dataset, training fingerprint or historical AutoML configuration"
            )
        if (
            baseline["version"] != decision["baseline_version"]
            or baseline["run_id"] != decision["baseline_run_id"]
            or baseline["tags"]["data_fingerprint"] != manifest.fingerprint
            or baseline["stage"] != "Production"
            or baseline["status"] != "READY"
            or baseline["champion"] != baseline["version"]
        ):
            raise RegistryError("Inconsistent saved Production version or source Run")
        if decision["eligible_for_staging"] is not completed["eligible_for_staging"]:
            raise RegistryError("Inconsistent eligibility in the saved decision")
        if decision["eligible_for_staging"] is False:
            raise AdmissionRejected("Saved candidate did not qualify for Staging")
        if (
            decision["eligible_for_staging"] is not True
            or decision["reasons"]
            or decision["configured_thresholds"] != THRESHOLDS
            or any(
                decision["checks"].get(key) is not True
                for key in (*PREREQUISITES, "f1_not_below_baseline", "roc_auc_within_tolerance")
            )
        ):
            raise RegistryError("Saved staging decision is missing mandatory admission checks")
        run_id = tracking["serving_run_id"]
        if (
            not re.fullmatch(r"[0-9a-f]{32}", run_id)
            or tracking != completed["serving"]
            or decision["candidate_run_id"] != run_id
            or tracking["model_uri"] != f"runs:/{run_id}/serving_model"
            or not re.fullmatch(r"[0-9a-f]{64}", tracking["mlflow_model_sha256"])
        ):
            raise RegistryError("Saved serving artifact is not tied to the completed cycle")
        metrics = decision["candidate_metrics"]
        tags = {
            "model_role": "candidate",
            "algorithm": str(meta["algorithm"]),
            "dataset": "bank-marketing",
            "schema_version": SCHEMA_VERSION,
            "positive_class": "1",
            "threshold": "0.5",
            "data_fingerprint": manifest.fingerprint,
            "training_fingerprint": training_digest,
            "retraining_id": retraining_id,
            "attempt_id": attempt,
            "check_id": check_id,
            "source_run_id": run_id,
            "baseline_version": baseline["version"],
            "baseline_run_id": baseline["run_id"],
            "model_sha256": tracking["mlflow_model_sha256"],
            "serving_uri": tracking["model_uri"],
            "validation_sha256": decision["validation_sha256"],
            "eligible_for_staging": "true",
            "validation_f1": str(metrics["f1"]),
            "validation_roc_auc": str(metrics["roc_auc"]),
            "validation_recall": str(metrics["recall"]),
            "git_sha": meta["git_sha"],
            "code_fingerprint": meta["code_fingerprint"],
        }
        return Receipt(
            retraining_id,
            attempt,
            check_id,
            run_id,
            tracking["model_uri"],
            tracking["mlflow_model_sha256"],
            tracking["experiment_id"],
            cycle_path(root, model),
            tags,
            baseline,
            decision,
            meta["git_sha"],
            meta["code_fingerprint"],
        )
    except (KeyError, TypeError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RegistryError(f"Invalid completed retraining receipt: {exc}") from exc


def check_serving_run(client: MlflowClient, receipt: Receipt) -> str:
    run = client.get_run(receipt.run_id)
    expected = {
        key: receipt.tags[key]
        for key in (
            "retraining_id",
            "attempt_id",
            "check_id",
            "data_fingerprint",
            "training_fingerprint",
            "algorithm",
            "git_sha",
            "code_fingerprint",
        )
    }
    if (
        run.info.status != "FINISHED"
        or getattr(run.info, "lifecycle_stage", "active") != "active"
        or run.info.experiment_id != receipt.experiment_id
        or run.data.tags.get("artifact_role") != "serving"
        or any(run.data.tags.get(key) != value for key, value in expected.items())
    ):
        raise RegistryError("Run is not the FINISHED serving Run for this cycle")
    for name, param in (("f1", "b_f1"), ("roc_auc", "b_roc_auc"), ("recall", "b_recall")):
        if run.data.metrics.get(param) != receipt.decision["candidate_metrics"][name]:
            raise RegistryError("Serving Run Validation metrics differ from saved decision")
    validate_signature(receipt.serving_uri)
    if tracking_checksum(f"{receipt.serving_uri}/model.pkl") != receipt.serving_sha:
        raise RegistryError("Serving artifact SHA-256 mismatch")
    return str(run.info.artifact_uri).rstrip("/") + "/serving_model"


def review_candidate(
    root: Path, client: MlflowClient, manifest: DataManifest, receipt: Receipt
) -> ReviewedCandidate:
    if production_snapshot(client, manifest) != receipt.baseline:
        raise RegistryError("Staging decision refers to stale Production")
    source = check_serving_run(client, receipt)
    baseline = load_registered_pipeline(MODEL_NAME, receipt.baseline["version"])
    serving = mlflow.sklearn.load_model(receipt.serving_uri)
    local = joblib.load(receipt.local_model)
    validation = load_development_window(root, "validation", manifest=manifest)
    features = feature_frame(validation)
    assert_predictions(baseline, load_registered_pipeline(MODEL_NAME, ALIAS), features)
    assert_predictions(local, serving, features)
    example = load_object(root / "config/baseline-example.json")
    if predict(local, example, 0.5) != predict(serving, example, 0.5):
        raise RegistryError("Serving artifact violates the common input contract")
    evaluated = evaluate_models(baseline, serving, validation, 0.5)
    if (
        evaluated.baseline.document() != receipt.decision["baseline_metrics"]
        or evaluated.candidate.document() != receipt.decision["candidate_metrics"]
    ):
        raise RegistryError("Recomputed Validation metrics do not match the saved decision")
    if not staging_decision(evaluated, 0.02, PREREQUISITES)["eligible_for_staging"]:
        raise AdmissionRejected("Recomputed Validation metrics failed admission")
    return ReviewedCandidate(receipt, source, baseline, serving, features, evaluated, example)
