"""Неизменяемая конфигурация A/B-экспериментов и черновик протокола этапа 9."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.config import SCHEMA_VERSION
from src.integrity import fingerprint
from src.metrics import POSITIVE_CLASS
from src.registry import MODEL_NAME
from src.registry_lifecycle import ReleaseBinding

ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}")
HEX64_PATTERN = re.compile(r"[0-9a-f]{64}")
HEX32_PATTERN = re.compile(r"[0-9a-f]{32}")

EXPERIMENT_TYPES = ("demonstration", "evaluation")
EXPERIMENT_STATUSES = ("created", "active", "closed")
ASSIGNMENT_ALGORITHM = "sha256_mod_10000"


class ABConfigError(ValueError):
    """Конфигурация A/B-эксперимента или роутера нарушает контракт."""


@dataclass(frozen=True)
class RouterSettings:
    host: str
    port: int
    db_path: Path
    tracking_uri: str
    model_name: str
    data_fingerprint: str
    schema_version: str
    positive_class: int
    threshold: float
    assignment_seed: int
    assignment_algorithm: str
    max_content_length_bytes: int
    verify_topology_on_predict: bool
    demo_mlflow_experiment: str
    evaluation_protocol_draft: dict[str, Any]


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    experiment_type: str
    model_name: str
    production_version: str
    candidate_version: str
    production_run_id: str
    candidate_run_id: str
    production_sha256: str
    candidate_sha256: str
    data_fingerprint: str
    training_fingerprint: str
    schema_version: str
    positive_class: int
    threshold_a: float
    threshold_b: float
    traffic_weight_a: int
    traffic_weight_b: int
    assignment_seed: int
    assignment_algorithm: str
    config_version: int
    config_fingerprint: str

    def canonical_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("config_fingerprint", None)
        return payload

    def public_document(self, status: str | None = None) -> dict[str, Any]:
        doc = asdict(self)
        if status is not None:
            doc["status"] = status
        return doc


def validate_experiment_id(value: object) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ABConfigError(f"Invalid experiment_id: {value!r}")
    return value


def _validate_hex(value: object, pattern: re.Pattern[str], label: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ABConfigError(f"Invalid {label}: {value!r}")
    return value


def _resolve_under_root(root: Path, raw: str) -> Path:
    candidate = Path(raw)
    resolved = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ABConfigError(f"Configured path escapes project root: {raw}")
    return resolved


def load_router_settings(root: Path, config_path: Path | None = None) -> RouterSettings:
    resolved_root = root.resolve()
    path = config_path if config_path is not None else resolved_root / "config/ab_router.json"
    try:
        raw = json.loads(path.read_bytes())
        if not isinstance(raw, dict):
            raise TypeError("config/ab_router.json must be a JSON object")
        tracking_raw = os.environ.get("MLFLOW_TRACKING_URI") or str(raw["tracking_uri"])
        tracking_uri = tracking_raw.rstrip("/")
        parsed = urlparse(tracking_uri)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ABConfigError(f"Invalid tracking_uri: {tracking_uri!r}")
        port_raw = os.environ.get("AB_PORT") or raw["port"]
        port = int(port_raw)
        if not 1 <= port <= 65535:
            raise ABConfigError(f"Invalid port: {port}")
        max_bytes = int(raw["max_content_length_bytes"])
        if max_bytes <= 1024:
            raise ABConfigError("max_content_length_bytes must exceed 1024")
        host = os.environ.get("AB_HOST") or str(raw["host"])
        db_raw = os.environ.get("AB_DB_PATH") or str(raw["db_path"])
        return RouterSettings(
            host=host,
            port=port,
            db_path=_resolve_under_root(resolved_root, db_raw),
            tracking_uri=tracking_uri,
            model_name=str(raw["model_name"]),
            data_fingerprint=_validate_hex(
                raw["data_fingerprint"], HEX64_PATTERN, "data_fingerprint"
            ),
            schema_version=str(raw["schema_version"]),
            positive_class=int(raw["positive_class"]),
            threshold=float(raw["threshold"]),
            assignment_seed=int(raw["assignment_seed"]),
            assignment_algorithm=str(raw["assignment_algorithm"]),
            max_content_length_bytes=max_bytes,
            verify_topology_on_predict=bool(raw.get("verify_topology_on_predict", True)),
            demo_mlflow_experiment=str(raw["demo_mlflow_experiment"]),
            evaluation_protocol_draft=dict(raw["evaluation_protocol_draft"]),
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        if isinstance(exc, ABConfigError):
            raise
        raise ABConfigError(f"Invalid router configuration: {exc}") from exc


def validate_traffic_weights(weight_a: int, weight_b: int) -> None:
    if (
        type(weight_a) is not int
        or type(weight_b) is not int
        or not 0 <= weight_a <= 100
        or not 0 <= weight_b <= 100
        or weight_a + weight_b != 100
    ):
        raise ABConfigError("Traffic weights must be integers from 0 to 100 summing to 100")


def build_experiment_config(
    *,
    experiment_id: str,
    experiment_type: str,
    model_name: str,
    production_version: str,
    candidate_version: str,
    production_run_id: str,
    candidate_run_id: str,
    production_sha256: str,
    candidate_sha256: str,
    data_fingerprint: str,
    training_fingerprint: str,
    schema_version: str = SCHEMA_VERSION,
    positive_class: int = POSITIVE_CLASS,
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    traffic_weight_a: int = 50,
    traffic_weight_b: int = 50,
    assignment_seed: int = 42,
    assignment_algorithm: str = ASSIGNMENT_ALGORITHM,
    config_version: int = 1,
) -> ExperimentConfig:
    valid_id = validate_experiment_id(experiment_id)
    if experiment_type not in EXPERIMENT_TYPES:
        raise ABConfigError(f"Unsupported experiment_type: {experiment_type!r}")
    if model_name != MODEL_NAME:
        raise ABConfigError(f"Unexpected model_name: {model_name!r}")
    if (
        not str(production_version).isdecimal()
        or not str(candidate_version).isdecimal()
        or str(production_version) == str(candidate_version)
    ):
        raise ABConfigError("Models A and B must have distinct numeric versions")
    validate_traffic_weights(traffic_weight_a, traffic_weight_b)
    if experiment_type == "evaluation" and (
        traffic_weight_a != 50 or traffic_weight_b != 50 or assignment_seed != 42
    ):
        raise ABConfigError(
            "Evaluation experiments require fixed 50/50 split and assignment_seed=42"
        )
    if schema_version != SCHEMA_VERSION:
        raise ABConfigError(f"Incompatible schema_version: {schema_version!r}")
    if positive_class != POSITIVE_CLASS:
        raise ABConfigError(f"positive_class must be {POSITIVE_CLASS}")
    if threshold_a != 0.5 or threshold_b != 0.5:
        raise ABConfigError("Both model thresholds must equal 0.5")
    if assignment_algorithm != ASSIGNMENT_ALGORITHM:
        raise ABConfigError(f"Unsupported assignment_algorithm: {assignment_algorithm!r}")
    if type(config_version) is not int or config_version < 1:
        raise ABConfigError("config_version must be a positive integer")

    prod_run_id = _validate_hex(production_run_id, HEX32_PATTERN, "production_run_id")
    cand_run_id = _validate_hex(candidate_run_id, HEX32_PATTERN, "candidate_run_id")
    prod_sha = _validate_hex(production_sha256, HEX64_PATTERN, "production_sha256")
    cand_sha = _validate_hex(candidate_sha256, HEX64_PATTERN, "candidate_sha256")
    data_fp = _validate_hex(data_fingerprint, HEX64_PATTERN, "data_fingerprint")
    train_fp = _validate_hex(training_fingerprint, HEX64_PATTERN, "training_fingerprint")
    prod_ver = str(production_version)
    cand_ver = str(candidate_version)
    seed_val = int(assignment_seed)
    thr_a = float(threshold_a)
    thr_b = float(threshold_b)

    canonical: dict[str, Any] = {
        "experiment_id": valid_id,
        "experiment_type": experiment_type,
        "model_name": model_name,
        "production_version": prod_ver,
        "candidate_version": cand_ver,
        "production_run_id": prod_run_id,
        "candidate_run_id": cand_run_id,
        "production_sha256": prod_sha,
        "candidate_sha256": cand_sha,
        "data_fingerprint": data_fp,
        "training_fingerprint": train_fp,
        "schema_version": schema_version,
        "positive_class": positive_class,
        "threshold_a": thr_a,
        "threshold_b": thr_b,
        "traffic_weight_a": traffic_weight_a,
        "traffic_weight_b": traffic_weight_b,
        "assignment_seed": seed_val,
        "assignment_algorithm": assignment_algorithm,
        "config_version": config_version,
    }
    return ExperimentConfig(
        experiment_id=valid_id,
        experiment_type=experiment_type,
        model_name=model_name,
        production_version=prod_ver,
        candidate_version=cand_ver,
        production_run_id=prod_run_id,
        candidate_run_id=cand_run_id,
        production_sha256=prod_sha,
        candidate_sha256=cand_sha,
        data_fingerprint=data_fp,
        training_fingerprint=train_fp,
        schema_version=schema_version,
        positive_class=positive_class,
        threshold_a=thr_a,
        threshold_b=thr_b,
        traffic_weight_a=traffic_weight_a,
        traffic_weight_b=traffic_weight_b,
        assignment_seed=seed_val,
        assignment_algorithm=assignment_algorithm,
        config_version=config_version,
        config_fingerprint=fingerprint(canonical),
    )


def build_release_binding(
    config: ExperimentConfig,
    *,
    experiment_data_sha256: str,
    experiment_config_sha256: str,
) -> ReleaseBinding:
    """Подготовка ReleaseBinding для RegistryLifecycle без создания фиктивного ReleaseVerifier."""
    return ReleaseBinding(
        production_version=config.production_version,
        candidate_version=config.candidate_version,
        production_sha256=config.production_sha256,
        candidate_sha256=config.candidate_sha256,
        data_fingerprint=config.data_fingerprint,
        training_fingerprint=config.training_fingerprint,
        experiment_data_sha256=_validate_hex(
            experiment_data_sha256, HEX64_PATTERN, "experiment_data_sha256"
        ),
        experiment_config_sha256=_validate_hex(
            experiment_config_sha256, HEX64_PATTERN, "experiment_config_sha256"
        ),
    )


def build_stage9_evaluation_draft(
    settings: RouterSettings,
    *,
    production_run_id: str,
    candidate_run_id: str,
    production_sha256: str,
    candidate_sha256: str,
    training_fingerprint: str,
) -> dict[str, Any]:
    draft = dict(settings.evaluation_protocol_draft)
    config = build_experiment_config(
        experiment_id=str(draft["experiment_id"]),
        experiment_type="evaluation",
        model_name=settings.model_name,
        production_version=str(draft["production_version"]),
        candidate_version=str(draft["candidate_version"]),
        production_run_id=production_run_id,
        candidate_run_id=candidate_run_id,
        production_sha256=production_sha256,
        candidate_sha256=candidate_sha256,
        data_fingerprint=settings.data_fingerprint,
        training_fingerprint=training_fingerprint,
        schema_version=settings.schema_version,
        positive_class=int(draft["positive_class"]),
        threshold_a=float(draft["threshold_a"]),
        threshold_b=float(draft["threshold_b"]),
        traffic_weight_a=int(draft["traffic_weight_a"]),
        traffic_weight_b=int(draft["traffic_weight_b"]),
        assignment_seed=int(draft["assignment_seed"]),
        assignment_algorithm=settings.assignment_algorithm,
        config_version=1,
    )
    return {
        "protocol_status": "draft_awaiting_stage9_statistical_approval",
        "holdout_opened": False,
        "sample_size": int(draft["sample_size"]),
        "assignment_unit": str(draft["assignment_unit"]),
        "observation_unit": str(draft["observation_unit"]),
        "primary_metric": str(draft["primary_metric"]),
        "fixed_horizon": bool(draft["fixed_horizon"]),
        "early_stopping_allowed": bool(draft["early_stopping_allowed"]),
        "power_caveats": [
            (
                "Stage 3 power simulation showed F1 delta +0.02..+0.05 may remain "
                "statistically non-significant on 6785 rows"
            ),
            "Lack of statistical significance does not prove equality of models A and B",
            (
                "Absence of true client_id limits person-level independence; "
                "assignment uses feature_group_id"
            ),
        ],
        "experiment_config": config.public_document(status="draft"),
    }
