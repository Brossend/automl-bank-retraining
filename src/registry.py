"""Регистрация и чтение исходной Production-версии MLflow."""

from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from filelock import FileLock
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from sklearn.pipeline import Pipeline

from src.baseline import assert_predictions
from src.config import SCHEMA_VERSION
from src.download_data import sha256
from src.schema import FEATURE_COLUMNS

MODEL_NAME = "bank-marketing-response"
ALIAS = "champion"
PRODUCTION = "Production"
STAGING = "Staging"
ARCHIVED = "Archived"
CHALLENGER = "challenger"


class RegistryError(ValueError):
    """Публикация нарушает состояние реестра базовой модели."""


def registry_lock_path(root: Path) -> Path:
    return root / ".runtime/mlflow/registry.lock"


def registry_lock(path: Path) -> FileLock:
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path), timeout=60)


def versions_for(client: MlflowClient) -> list[ModelVersion]:
    return list(client.search_model_versions(f"name = '{MODEL_NAME}'"))


def aliases_for(client: MlflowClient) -> dict[str, str]:
    return {
        name: str(number)
        for name, number in client.get_registered_model(MODEL_NAME).aliases.items()
    }


def resolve_production(client: MlflowClient) -> ModelVersion:
    versions = [model for model in versions_for(client) if model.current_stage == PRODUCTION]
    if len(versions) != 1:
        raise RegistryError("Registry must have exactly one Production version")
    model = versions[0]
    if model.status != "READY" or aliases_for(client).get(ALIAS) != str(model.version):
        raise RegistryError("Production must be READY and match champion")
    return model


def model_uri(version: str | int) -> str:
    return f"models:/{MODEL_NAME}/{version}"


def tracking_checksum(uri: str) -> str:
    with TemporaryDirectory() as directory:
        artifact = mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=directory)
        return sha256(Path(artifact).read_bytes())


def validate_signature(uri: str) -> None:
    signature = mlflow.models.get_model_info(uri).signature
    if (
        signature is None
        or signature.inputs is None
        or tuple(signature.inputs.input_names()) != FEATURE_COLUMNS
    ):
        raise RegistryError(f"Model signature does not declare the 15 approved features: {uri}")


def validate_model_version(client: MlflowClient, model: ModelVersion, data_fingerprint: str) -> str:
    expected = {
        "data_fingerprint": data_fingerprint,
        "schema_version": SCHEMA_VERSION,
        "threshold": "0.5",
        "positive_class": "1",
        "source_run_id": model.run_id,
        "dataset": "bank-marketing",
    }
    if (
        model.status != "READY"
        or not model.run_id
        or any(model.tags.get(name) != value for name, value in expected.items())
    ):
        raise RegistryError("Model version is not READY or lacks compatible provenance")
    run = client.get_run(model.run_id)
    if run.info.status != "FINISHED" or not model.source.startswith(
        run.info.artifact_uri.rstrip("/") + "/"
    ):
        raise RegistryError("Model artifact is not linked to its FINISHED source Run")
    digest = tracking_checksum(f"{model_uri(model.version)}/model.pkl")
    if model.tags.get("model_role") == "candidate" and model.tags.get("model_sha256") != digest:
        raise RegistryError("Candidate artifact SHA-256 does not match Registry metadata")
    return digest


def load_registered_pipeline(name: str, version: str | int) -> Pipeline:
    selector = str(version)
    uri = f"models:/{name}/{selector}" if selector.isdecimal() else f"models:/{name}@{selector}"
    model: Pipeline = mlflow.sklearn.load_model(uri)
    return model


def register_baseline(
    client: MlflowClient,
    model_uri: str,
    run_id: str,
    tags: dict[str, str],
    expected_model: Pipeline,
    examples: pd.DataFrame,
    lock_path: Path,
) -> tuple[ModelVersion, bool]:
    with registry_lock(lock_path):
        return _register(client, model_uri, run_id, tags, expected_model, examples)


def _register(
    client: MlflowClient,
    model_uri: str,
    run_id: str,
    tags: dict[str, str],
    expected_model: Pipeline,
    examples: pd.DataFrame,
) -> tuple[ModelVersion, bool]:
    try:
        registered = client.get_registered_model(MODEL_NAME)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        registered = client.create_registered_model(MODEL_NAME)
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    production = [model for model in versions if model.current_stage == PRODUCTION]
    if len(production) > 1:
        raise RegistryError("Multiple Production versions exist. Registry requires manual review")
    candidates = production or [
        model for model in versions if model.current_stage == "None" and _matches(model, tags)
    ]
    champion = registered.aliases.get(ALIAS)
    created = False
    if candidates:
        if len(candidates) > 1:
            raise RegistryError("Multiple unfinished baseline registrations exist")
        candidate = candidates[0]
        if not _matches(candidate, tags):
            raise RegistryError("Existing Production baseline uses different data or configuration")
        if champion is not None and str(champion) != str(candidate.version):
            raise RegistryError("Existing champion alias points to a different model version")
    else:
        if versions or champion is not None:
            raise RegistryError("Registry has existing versions with a different baseline identity")
        candidate = mlflow.register_model(
            model_uri, MODEL_NAME, tags={**tags, "source_run_id": run_id}
        )
        created = True

    candidate = client.get_model_version(MODEL_NAME, candidate.version)
    if candidate.status != "READY" or not _matches(candidate, tags):
        raise RegistryError("Baseline model version is not ready or has incomplete metadata")
    assert_predictions(
        expected_model, load_registered_pipeline(MODEL_NAME, candidate.version), examples
    )
    if candidate.current_stage != PRODUCTION:
        client.transition_model_version_stage(MODEL_NAME, candidate.version, PRODUCTION)
    if champion is None:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, candidate.version)
    verified = client.get_model_version(MODEL_NAME, candidate.version)
    if (
        verified.current_stage != PRODUCTION
        or verified.status != "READY"
        or str(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version)
        != str(verified.version)
    ):
        raise RegistryError("Could not verify Production and champion after registration")
    assert_predictions(expected_model, load_registered_pipeline(MODEL_NAME, ALIAS), examples)
    return verified, created


def _matches(version: ModelVersion, tags: dict[str, str]) -> bool:
    return (
        bool(version.run_id)
        and version.tags.get("source_run_id") == version.run_id
        and all(version.tags.get(name) == value for name, value in tags.items())
    )
