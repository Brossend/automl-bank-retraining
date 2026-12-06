"""Проверяемая регистрация финализированной модели в Staging."""

import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from sklearn.pipeline import Pipeline

from src.baseline import assert_predictions
from src.candidate import production_snapshot
from src.download_data import sha256
from src.inference import predict
from src.integrity import DataManifest
from src.registry import (
    ALIAS,
    CHALLENGER,
    MODEL_NAME,
    STAGING,
    RegistryError,
    aliases_for,
    load_registered_pipeline,
    model_uri,
    resolve_production,
    validate_model_version,
    validate_signature,
    versions_for,
)
from src.registry_receipt import ReviewedCandidate

ALGORITHM_LABELS = {
    "lightgbm": "LightGBM",
    "gbc": "Gradient Boosting Classifier",
    "rf": "Random Forest",
    "et": "Extra Trees",
    "lr": "Logistic Regression",
    "dt": "Decision Tree",
}


def describe(model: ModelVersion) -> dict[str, Any]:
    return {
        "version": str(model.version),
        "stage": model.current_stage,
        "status": model.status,
        "source": model.source,
        "run_id": model.run_id,
        "uri": model_uri(model.version),
        "tags": dict(model.tags),
    }


def state(client: MlflowClient) -> dict[str, Any]:
    models = sorted(versions_for(client), key=lambda model: int(model.version))
    return {
        "model_name": MODEL_NAME,
        "aliases": aliases_for(client),
        "versions": [describe(model) for model in models],
    }


def checked_state(client: MlflowClient, manifest: DataManifest) -> dict[str, Any]:
    production = production_snapshot(client, manifest)
    current = state(client)
    staging = [model for model in current["versions"] if model["stage"] == STAGING]
    challenger = current["aliases"].get(CHALLENGER)
    if len(staging) > 1 or challenger != (staging[0]["version"] if staging else None):
        raise RegistryError("Registry Staging and challenger are inconsistent")
    if staging:
        verify_version(client, manifest, staging[0]["version"])
    return {**current, "production": production, "staging": staging}


def verify_version(client: MlflowClient, manifest: DataManifest, selector: str) -> dict[str, Any]:
    model = (
        client.get_model_version(MODEL_NAME, selector)
        if selector.isdecimal()
        else client.get_model_version_by_alias(MODEL_NAME, selector)
    )
    digest = validate_model_version(client, model, manifest.fingerprint)
    if selector.isdecimal():
        validate_signature(model_uri(selector))
    else:
        alias_uri = f"models:/{MODEL_NAME}@{selector}"
        with TemporaryDirectory() as directory:
            local_dir = Path(
                mlflow.artifacts.download_artifacts(artifact_uri=alias_uri, dst_path=directory)
            )
            validate_signature(str(local_dir))
            if sha256((local_dir / "model.pkl").read_bytes()) != digest:
                raise RegistryError("Alias artifact SHA-256 differs from its numeric version")
    return {**describe(model), "selector": selector, "model_sha256": digest}


def wait_ready(client: MlflowClient, number: str, timeout: float) -> ModelVersion:
    deadline = time.monotonic() + timeout
    while True:
        model = client.get_model_version(MODEL_NAME, number)
        if model.status == "READY":
            return model
        remaining = deadline - time.monotonic()
        if model.status != "PENDING_REGISTRATION" or remaining <= 0:
            raise RegistryError(f"Version {number} did not reach READY: {model.status}")
        time.sleep(min(0.5, remaining))


def verify_predictions(
    client: MlflowClient,
    manifest: DataManifest,
    reviewed: ReviewedCandidate,
    selector: str,
    expected: Pipeline,
    expected_sha: str,
    expected_version: str,
) -> dict[str, Any]:
    verified = verify_version(client, manifest, selector)
    if verified["model_sha256"] != expected_sha or verified["version"] != expected_version:
        raise RegistryError(f"Unexpected version or artifact SHA-256 for {selector}")
    pipeline = load_registered_pipeline(MODEL_NAME, selector)
    assert_predictions(expected, pipeline, reviewed.features)
    prediction = predict(pipeline, reviewed.example, 0.5)
    return {
        **verified,
        "validation_rows": len(reviewed.features),
        "probability_atol": 1e-12,
        "prediction_example": {**prediction, "model_version": expected_version, "threshold": 0.5},
    }


def register_reviewed(
    client: MlflowClient, manifest: DataManifest, reviewed: ReviewedCandidate, timeout: float
) -> tuple[dict[str, Any], bool]:
    """Caller holds the shared Registry lock through review and this operation."""
    receipt = reviewed.receipt
    baseline = receipt.baseline
    if production_snapshot(client, manifest) != baseline:
        raise RegistryError("Production changed after candidate review")
    models = versions_for(client)
    matching = [
        model
        for model in models
        if model.run_id == receipt.run_id
        or model.source == reviewed.artifact_source
        or model.tags.get("retraining_id") == receipt.retraining_id
        or model.tags.get("source_run_id") == receipt.run_id
    ]
    if len(matching) > 1:
        raise RegistryError("Multiple Registry versions claim the completed candidate")
    existing = matching[0] if matching else None
    if existing and (
        existing.run_id != receipt.run_id
        or existing.source != reviewed.artifact_source
        or existing.current_stage not in {"None", STAGING}
        or any(existing.tags.get(key) != val for key, val in receipt.tags.items())
    ):
        raise RegistryError("Existing candidate version has incompatible provenance or stage")
    number = str(existing.version) if existing else None
    challenger = aliases_for(client).get(CHALLENGER)
    staging = {str(model.version) for model in models if model.current_stage == STAGING}
    if staging - {number} or (challenger is not None and (challenger != number or not staging)):
        raise RegistryError("Unexpected Staging version or conflicting challenger")
    reused = bool(existing and existing.current_stage == STAGING and challenger == number)
    if number is None:
        scores = reviewed.evaluation.candidate.scores
        algorithm_id = receipt.tags.get("algorithm", "unknown")
        algorithm_label = ALGORITHM_LABELS.get(algorithm_id, algorithm_id)
        description = (
            "Прогноз отклика клиента на предложение банковского депозита. "
            f"Алгоритм {algorithm_label}, источник данных UCI Bank Marketing. "
            f"Validation: F1 {scores['f1']:.6f}, ROC-AUC {scores['roc_auc']:.6f}, "
            f"Recall {scores['recall']:.6f}. "
            "Допуск в Staging: F1 не ниже Production, потеря ROC-AUC не более 0,02, "
            "артефакт и контракт инференса проверены. "
            "Для выпуска требуется независимая A/B-проверка."
        )
        number = str(
            client.create_model_version(
                MODEL_NAME,
                source=reviewed.artifact_source,
                run_id=receipt.run_id,
                tags=receipt.tags,
                description=description,
                await_creation_for=0,
            ).version
        )
    model = wait_ready(client, number, timeout)
    if (
        model.run_id != receipt.run_id
        or model.source != reviewed.artifact_source
        or any(model.tags.get(key) != val for key, val in receipt.tags.items())
    ):
        raise RegistryError("READY version has incompatible candidate provenance")
    verify_predictions(
        client, manifest, reviewed, number, reviewed.serving, receipt.serving_sha, number
    )
    if str(resolve_production(client).version) != baseline["version"]:
        raise RegistryError("Production changed before Staging transition")
    if model.current_stage == "None":
        client.transition_model_version_stage(MODEL_NAME, number, STAGING)
    elif model.current_stage != STAGING:
        raise RegistryError("Candidate moved to an incompatible stage")
    actual_challenger = aliases_for(client).get(CHALLENGER)
    if actual_challenger is None:
        client.set_registered_model_alias(MODEL_NAME, CHALLENGER, number)
    elif actual_challenger != number:
        raise RegistryError("challenger changed during registration")

    final = checked_state(client, manifest)
    if final["production"] != baseline or final["aliases"].get(CHALLENGER) != number:
        raise RegistryError("Registry topology changed during registration")
    verification = {}
    for selector, pipeline, digest, version in (
        (baseline["version"], reviewed.baseline, baseline["model_sha256"], baseline["version"]),
        (ALIAS, reviewed.baseline, baseline["model_sha256"], baseline["version"]),
        (number, reviewed.serving, receipt.serving_sha, number),
        (CHALLENGER, reviewed.serving, receipt.serving_sha, number),
    ):
        verification[selector] = verify_predictions(
            client, manifest, reviewed, selector, pipeline, digest, version
        )
    return {
        "state": final,
        "verification": verification,
        "candidate": verification[number],
        "validation": {
            "A": reviewed.evaluation.baseline.document(),
            "B": reviewed.evaluation.candidate.document(),
        },
    }, reused
