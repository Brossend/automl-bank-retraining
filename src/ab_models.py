"""Загрузка, проверка и локальный кеш зарегистрированных моделей A и B."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.pipeline import Pipeline

from src.ab_config import ExperimentConfig, RouterSettings
from src.metrics import CLASS_ORDER, POSITIVE_CLASS
from src.registry import (
    ALIAS,
    CHALLENGER,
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

LOGGER = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """Модели A или B недоступны или не прошли проверку целостности."""


class TopologyChangedError(ModelUnavailableError):
    """Активная топология MLflow Registry изменилась относительно конфигурации эксперимента."""


@dataclass(frozen=True)
class LoadedModel:
    model_name: str
    version: str
    run_id: str
    sha256: str
    threshold: float
    pipeline: Pipeline


@dataclass(frozen=True)
class ModelBundle:
    experiment_id: str
    config_fingerprint: str
    model_a: LoadedModel
    model_b: LoadedModel


def resolve_current_pair(client: MlflowClient, settings: RouterSettings) -> dict[str, Any]:
    """Разрешить актуальные Production и Staging версии через champion/challenger и проверить их."""
    try:
        prod = resolve_production(client)
        prod_sha = validate_model_version(client, prod, settings.data_fingerprint)
        validate_signature(model_uri(prod.version))

        versions = versions_for(client)
        aliases = aliases_for(client)
        staging_versions = [item for item in versions if item.current_stage == STAGING]
        if len(staging_versions) != 1:
            raise RegistryError("Registry must have exactly one Staging version for A/B routing")
        cand = staging_versions[0]
        if cand.status != "READY" or aliases.get(CHALLENGER) != str(cand.version):
            raise RegistryError("Staging candidate must be READY and match challenger alias")
        cand_sha = validate_model_version(client, cand, settings.data_fingerprint)
        validate_signature(model_uri(cand.version))
        training_fp = cand.tags.get("training_fingerprint")
        if not training_fp:
            raise RegistryError("Candidate version lacks training_fingerprint tag")
        if cand.tags.get("eligible_for_staging") != "true":
            raise RegistryError("Candidate version is not marked eligible_for_staging=true")
        if str(prod.version) == str(cand.version):
            raise RegistryError("Production and Staging cannot point to the same version")
        return {
            "model_name": settings.model_name,
            "production_version": str(prod.version),
            "candidate_version": str(cand.version),
            "production_run_id": str(prod.run_id),
            "candidate_run_id": str(cand.run_id),
            "production_sha256": prod_sha,
            "candidate_sha256": cand_sha,
            "data_fingerprint": settings.data_fingerprint,
            "training_fingerprint": str(training_fp),
            "schema_version": str(prod.tags.get("schema_version")),
            "positive_class": int(prod.tags.get("positive_class", POSITIVE_CLASS)),
            "threshold_a": float(prod.tags.get("threshold", settings.threshold)),
            "threshold_b": float(cand.tags.get("threshold", settings.threshold)),
            "champion_alias_version": aliases.get(ALIAS),
            "challenger_alias_version": aliases.get(CHALLENGER),
        }
    except (RegistryError, MlflowException, ValueError) as exc:
        raise ModelUnavailableError(
            f"Cannot resolve verified A/B pair from Registry: {exc}"
        ) from exc


def verify_registry_topology(client: MlflowClient, config: ExperimentConfig) -> None:
    """Проверить, что активная топология MLflow Registry не изменилась с момента фиксации."""
    try:
        versions = versions_for(client)
        aliases = aliases_for(client)
        prod_versions = [item for item in versions if item.current_stage == "Production"]
        staging_versions = [item for item in versions if item.current_stage == STAGING]
        if len(prod_versions) != 1 or len(staging_versions) != 1:
            raise TopologyChangedError(
                "Active Registry topology changed: expected single Production and single Staging"
            )
        prod, cand = prod_versions[0], staging_versions[0]
        if (
            str(prod.version) != config.production_version
            or prod.status != "READY"
            or str(prod.run_id) != config.production_run_id
            or aliases.get(ALIAS) != config.production_version
        ):
            raise TopologyChangedError("Production version or champion alias changed in Registry")
        if (
            str(cand.version) != config.candidate_version
            or cand.status != "READY"
            or str(cand.run_id) != config.candidate_run_id
            or aliases.get(CHALLENGER) != config.candidate_version
        ):
            raise TopologyChangedError("Staging version or challenger alias changed in Registry")
    except TopologyChangedError:
        raise
    except (MlflowException, OSError, ValueError) as exc:
        raise ModelUnavailableError(f"Failed to verify MLflow Registry state: {exc}") from exc


def _validate_pipeline(pipeline: Pipeline, version: str) -> None:
    if not callable(getattr(pipeline, "predict_proba", None)):
        raise ModelUnavailableError(f"Registered model v{version} does not expose predict_proba")
    classes = tuple(getattr(pipeline, "classes_", ()))
    if classes != CLASS_ORDER:
        raise ModelUnavailableError(
            f"Registered model v{version} has unexpected class order {classes!r}, "
            f"expected {CLASS_ORDER}"
        )


def load_verified_bundle(client: MlflowClient, config: ExperimentConfig) -> ModelBundle:
    """Загрузить и проверить обе модели по фиксированным числовым версиям."""
    verify_registry_topology(client, config)
    try:
        prod_meta = client.get_model_version(config.model_name, config.production_version)
        cand_meta = client.get_model_version(config.model_name, config.candidate_version)
        prod_sha = validate_model_version(client, prod_meta, config.data_fingerprint)
        cand_sha = validate_model_version(client, cand_meta, config.data_fingerprint)
        if prod_sha != config.production_sha256:
            raise ModelUnavailableError("Production model SHA-256 differs from experiment config")
        if cand_sha != config.candidate_sha256:
            raise ModelUnavailableError("Candidate model SHA-256 differs from experiment config")
        validate_signature(model_uri(config.production_version))
        validate_signature(model_uri(config.candidate_version))
        pipeline_a = load_registered_pipeline(config.model_name, config.production_version)
        pipeline_b = load_registered_pipeline(config.model_name, config.candidate_version)
        _validate_pipeline(pipeline_a, config.production_version)
        _validate_pipeline(pipeline_b, config.candidate_version)
        return ModelBundle(
            experiment_id=config.experiment_id,
            config_fingerprint=config.config_fingerprint,
            model_a=LoadedModel(
                model_name=config.model_name,
                version=config.production_version,
                run_id=config.production_run_id,
                sha256=prod_sha,
                threshold=config.threshold_a,
                pipeline=pipeline_a,
            ),
            model_b=LoadedModel(
                model_name=config.model_name,
                version=config.candidate_version,
                run_id=config.candidate_run_id,
                sha256=cand_sha,
                threshold=config.threshold_b,
                pipeline=pipeline_b,
            ),
        )
    except ModelUnavailableError:
        raise
    except (RegistryError, MlflowException, OSError, ValueError) as exc:
        raise ModelUnavailableError(f"Failed to load A/B model bundle: {exc}") from exc


class RouterModelCache:
    """Потокобезопасный локальный кеш предварительно загруженных моделей."""

    def __init__(
        self,
        client: MlflowClient,
        *,
        verify_topology_on_predict: bool = True,
    ) -> None:
        self.client = client
        self.verify_topology_on_predict = verify_topology_on_predict
        self._lock = threading.RLock()
        self._bundles: dict[str, ModelBundle] = {}

    def preload(self, config: ExperimentConfig) -> ModelBundle:
        with self._lock:
            cached = self._bundles.get(config.experiment_id)
            if cached is not None and cached.config_fingerprint == config.config_fingerprint:
                if self.verify_topology_on_predict:
                    verify_registry_topology(self.client, config)
                return cached
            bundle = load_verified_bundle(self.client, config)
            self._bundles[config.experiment_id] = bundle
            LOGGER.info(
                "Preloaded A/B models for %s: A=v%s, B=v%s",
                config.experiment_id,
                config.production_version,
                config.candidate_version,
            )
            return bundle

    def get_bundle(self, config: ExperimentConfig) -> ModelBundle:
        with self._lock:
            cached = self._bundles.get(config.experiment_id)
            if cached is None or cached.config_fingerprint != config.config_fingerprint:
                return self.preload(config)
            if self.verify_topology_on_predict:
                try:
                    verify_registry_topology(self.client, config)
                except TopologyChangedError:
                    self._bundles.pop(config.experiment_id, None)
                    raise
            return cached

    def is_cached(self, config: ExperimentConfig) -> bool:
        with self._lock:
            cached = self._bundles.get(config.experiment_id)
            return cached is not None and cached.config_fingerprint == config.config_fingerprint

    def evict(self, experiment_id: str) -> None:
        with self._lock:
            self._bundles.pop(experiment_id, None)
