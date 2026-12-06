"""Регистрация и чтение исходной Production-версии MLflow."""

from pathlib import Path

import mlflow
import pandas as pd
from filelock import FileLock
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from sklearn.pipeline import Pipeline

from src.baseline import assert_predictions

MODEL_NAME = "bank-marketing-response"
ALIAS = "champion"
PRODUCTION = "Production"


class RegistryError(ValueError):
    """Публикация нарушает состояние реестра базовой модели."""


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
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path), timeout=60):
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
