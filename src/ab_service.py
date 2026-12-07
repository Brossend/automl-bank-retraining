"""Сервисный слой A/B-маршрутизации, валидации контракта и журналирования."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping
from typing import Any

from src.ab_config import ABConfigError, RouterSettings
from src.ab_models import ModelUnavailableError, RouterModelCache, TopologyChangedError
from src.ab_store import (
    ABStore,
    ExperimentConflictError,
    ExperimentNotFoundError,
    RequestConflictError,
    RoutingChangedError,
    StoreError,
)
from src.inference import predict
from src.integrity import fingerprint
from src.schema import FEATURE_COLUMNS, SchemaError, prediction_frame

LOGGER = logging.getLogger(__name__)
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,119}")
REQUIRED_FIELDS = frozenset({"experiment_id", "request_id", "assignment_unit_id", "features"})
ALLOWED_FIELDS = REQUIRED_FIELDS | {"row_id"}
MAX_ROUTING_ATTEMPTS = 8


class RequestValidationError(ValueError):
    """Входной HTTP-запрос нарушает строгий контракт /predict."""

    def __init__(
        self, message: str, *, http_status: int = 422, code: str = "validation_error"
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.code = code


class ABRouterService:
    def __init__(
        self,
        settings: RouterSettings,
        store: ABStore,
        cache: RouterModelCache,
    ) -> None:
        self.settings = settings
        self.store = store
        self.cache = cache

    def preload_active_experiments(self) -> list[str]:
        loaded: list[str] = []
        for experiment in self.store.list_experiments(status="active"):
            self.cache.preload(experiment.config)
            loaded.append(experiment.config.experiment_id)
        return loaded

    def ready_check(self) -> dict[str, Any]:
        self.store.ping()
        active = self.store.list_experiments(status="active")
        verified: list[dict[str, str]] = []
        for item in active:
            bundle = self.cache.get_bundle(item.config)
            verified.append(
                {
                    "experiment_id": item.config.experiment_id,
                    "production_version": bundle.model_a.version,
                    "candidate_version": bundle.model_b.version,
                    "config_fingerprint": item.config.config_fingerprint,
                }
            )
        return {"status": "ready", "active_experiments": verified}

    def get_experiment_info(self, experiment_id: str) -> dict[str, Any]:
        return self.store.get_experiment(experiment_id).public_document()

    def get_experiment_stats(self, experiment_id: str) -> dict[str, Any]:
        return self.store.stats(experiment_id)

    @staticmethod
    def _validate_token(value: object, label: str) -> str:
        if not isinstance(value, str) or not REQUEST_ID_PATTERN.fullmatch(value):
            raise RequestValidationError(
                f"Invalid {label}: expected 1..120 safe identifier characters"
            )
        return value

    def _validate_request(
        self, raw_payload: object
    ) -> tuple[str, str, str, str | None, dict[str, object], str]:
        if not isinstance(raw_payload, Mapping):
            raise RequestValidationError(
                "Request body must be a JSON object", http_status=400, code="invalid_json"
            )
        keys = set(raw_payload.keys())
        missing = REQUIRED_FIELDS - keys
        extra = keys - ALLOWED_FIELDS
        if missing or extra:
            raise RequestValidationError(
                f"Invalid request keys. Missing: {sorted(missing)}, extra: {sorted(extra)}"
            )
        experiment_id = self._validate_token(raw_payload["experiment_id"], "experiment_id")
        request_id = self._validate_token(raw_payload["request_id"], "request_id")
        assignment_unit_id = self._validate_token(
            raw_payload["assignment_unit_id"], "assignment_unit_id"
        )
        row_id_raw = raw_payload.get("row_id")
        row_id = self._validate_token(row_id_raw, "row_id") if row_id_raw is not None else None
        features_raw = raw_payload["features"]
        if not isinstance(features_raw, Mapping):
            raise RequestValidationError("'features' must be a JSON object")
        try:
            prediction_frame(features_raw)
        except SchemaError as exc:
            raise RequestValidationError(str(exc)) from exc
        canonical_features = {name: features_raw[name] for name in FEATURE_COLUMNS}
        input_fp = fingerprint(canonical_features)
        return experiment_id, request_id, assignment_unit_id, row_id, canonical_features, input_fp

    def _safe_log_failure(
        self,
        *,
        experiment_id: str | None,
        request_id: str | None,
        assignment_unit_id: str | None,
        error_code: str,
        http_status: int,
        message: str,
    ) -> None:
        try:
            self.store.log_failure(
                experiment_id=experiment_id,
                request_id=request_id,
                assignment_unit_id=assignment_unit_id,
                error_code=error_code,
                http_status=http_status,
                message=message,
            )
        except StoreError:
            LOGGER.exception("Failed to write request_failures audit record")

    def predict_request(self, raw_payload: object) -> tuple[dict[str, Any], int]:
        exp_id: str | None = None
        req_id: str | None = None
        unit_id: str | None = None
        if isinstance(raw_payload, Mapping):
            exp_id = (
                str(raw_payload["experiment_id"])[:120]
                if isinstance(raw_payload.get("experiment_id"), str)
                else None
            )
            req_id = (
                str(raw_payload["request_id"])[:120]
                if isinstance(raw_payload.get("request_id"), str)
                else None
            )
            unit_id = (
                str(raw_payload["assignment_unit_id"])[:120]
                if isinstance(raw_payload.get("assignment_unit_id"), str)
                else None
            )

        try:
            exp_id, req_id, unit_id, row_id, features, input_fp = self._validate_request(
                raw_payload
            )
            for _ in range(MAX_ROUTING_ATTEMPTS):
                stored = self.store.get_experiment(exp_id)
                config = stored.config
                if stored.status != "active":
                    raise ExperimentConflictError(
                        f"Experiment {exp_id!r} is {stored.status}, not active"
                    )
                if config.experiment_type == "evaluation" and row_id is None:
                    raise RequestValidationError("row_id is required for evaluation experiments")
                existing = self.store.lookup_prediction(
                    exp_id, req_id, unit_id, input_fp, row_id=row_id
                )
                if existing is not None:
                    return existing.response_payload(), 200

                bundle = self.cache.get_bundle(config)
                started = time.perf_counter()
                assignment = self.store.routing_assignment(config, unit_id)
                selected = bundle.model_a if assignment.group == "A" else bundle.model_b
                if not callable(getattr(selected.pipeline, "predict_proba", None)):
                    raise ModelUnavailableError(
                        f"Cached model v{selected.version} has no predict_proba"
                    )
                result = predict(selected.pipeline, features, assignment.threshold)
                try:
                    saved, _ = self.store.save_prediction(
                        config=config,
                        request_id=req_id,
                        row_id=row_id,
                        assignment_unit_id=unit_id,
                        assignment=assignment,
                        input_fingerprint=input_fp,
                        prediction=int(result["prediction"]),
                        probability_yes=float(result["probability_yes"]),
                        latency_ms=(time.perf_counter() - started) * 1000.0,
                        features=features,
                    )
                except RoutingChangedError:
                    continue
                return saved.response_payload(), 200
            raise StoreError("Traffic weights changed too often to commit the prediction")
        except RequestValidationError as exc:
            self._safe_log_failure(
                experiment_id=exp_id,
                request_id=req_id,
                assignment_unit_id=unit_id,
                error_code=exc.code,
                http_status=exc.http_status,
                message=str(exc),
            )
            return {"error": str(exc), "code": exc.code, "status": exc.http_status}, exc.http_status
        except ExperimentNotFoundError as exc:
            self._safe_log_failure(
                experiment_id=exp_id,
                request_id=req_id,
                assignment_unit_id=unit_id,
                error_code="experiment_not_found",
                http_status=404,
                message=str(exc),
            )
            return {"error": str(exc), "code": "experiment_not_found", "status": 404}, 404
        except (ExperimentConflictError, RequestConflictError) as exc:
            code = (
                "request_conflict"
                if isinstance(exc, RequestConflictError)
                else "experiment_inactive"
            )
            self._safe_log_failure(
                experiment_id=exp_id,
                request_id=req_id,
                assignment_unit_id=unit_id,
                error_code=code,
                http_status=409,
                message=str(exc),
            )
            return {"error": str(exc), "code": code, "status": 409}, 409
        except (TopologyChangedError, ModelUnavailableError, StoreError) as exc:
            code = (
                "registry_topology_changed"
                if isinstance(exc, TopologyChangedError)
                else "service_unavailable"
            )
            if not isinstance(exc, StoreError):
                self._safe_log_failure(
                    experiment_id=exp_id,
                    request_id=req_id,
                    assignment_unit_id=unit_id,
                    error_code=code,
                    http_status=503,
                    message=str(exc),
                )
            return {"error": str(exc), "code": code, "status": 503}, 503
        except (ABConfigError, Exception) as exc:
            LOGGER.exception("Unexpected error during A/B /predict")
            self._safe_log_failure(
                experiment_id=exp_id,
                request_id=req_id,
                assignment_unit_id=unit_id,
                error_code="internal_error",
                http_status=500,
                message=str(exc),
            )
            return {"error": "Internal router error", "code": "internal_error", "status": 500}, 500
