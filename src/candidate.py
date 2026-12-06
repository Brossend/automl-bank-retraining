"""Сравнение моделей и проверка исходной Production-версии."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from mlflow import MlflowClient
from numpy import float64
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from src.baseline import feature_frame
from src.config import PROCESSED_DIR
from src.data import load_development_window
from src.integrity import DataManifest, IntegrityError
from src.metrics import Quality, evaluate, probability_yes
from src.registry import (
    MODEL_NAME,
    RegistryError,
    load_registered_pipeline,
    resolve_production,
    validate_model_version,
)

VALIDATION_SHA = (PROCESSED_DIR / "validation.csv").as_posix()


@dataclass(frozen=True)
class Evaluation:
    baseline: Quality
    candidate: Quality
    a_probability: NDArray[float64]
    b_probability: NDArray[float64]

    def document(self) -> dict[str, object]:
        differences = {}
        for name, a in self.baseline.scores.items():
            b = self.candidate.scores[name]
            differences[name] = b - a if a is not None and b is not None else None
        return {
            "baseline": self.baseline.document(),
            "candidate": self.candidate.document(),
            "difference_b_minus_a": differences,
        }


def evaluate_models(
    baseline: Pipeline, candidate: Pipeline, frame: pd.DataFrame, threshold: float
) -> Evaluation:
    features = feature_frame(frame)
    a_probability = probability_yes(baseline, features)
    b_probability = probability_yes(candidate, features)
    return Evaluation(
        evaluate(frame["y"], a_probability, threshold),
        evaluate(frame["y"], b_probability, threshold),
        a_probability,
        b_probability,
    )


def staging_decision(
    evaluation: Evaluation, tolerance: float, checks: dict[str, bool]
) -> dict[str, object]:
    a, b = evaluation.baseline.scores, evaluation.candidate.scores
    a_f1, b_f1 = a["f1"], b["f1"]
    a_auc, b_auc = a["roc_auc"], b["roc_auc"]
    criteria = {
        **checks,
        "f1_not_below_baseline": a_f1 is not None and b_f1 is not None and b_f1 >= a_f1,
        "roc_auc_within_tolerance": (
            a_auc is not None and b_auc is not None and b_auc >= a_auc - tolerance
        ),
    }
    reasons = [name for name, passed in criteria.items() if not passed]
    return {"eligible_for_staging": not reasons, "checks": criteria, "reasons": reasons}


def production_snapshot(client: MlflowClient, manifest: DataManifest) -> dict[str, Any]:
    try:
        model = resolve_production(client)
        digest = validate_model_version(client, model, manifest.fingerprint)
    except RegistryError as exc:
        raise IntegrityError(str(exc)) from exc
    run = client.get_run(model.run_id)
    validation_digest = model.tags.get(
        "validation_sha256", run.data.params.get("validation_sha256")
    )
    if validation_digest != manifest.files[VALIDATION_SHA]:
        raise IntegrityError("Production baseline and candidate must use the same Validation file")
    return {
        "name": MODEL_NAME,
        "version": str(model.version),
        "status": model.status,
        "stage": model.current_stage,
        "champion": str(model.version),
        "production_versions": 1,
        "run_id": model.run_id,
        "artifact_source": model.source,
        "tags": model.tags,
        "model_sha256": digest,
    }


def compare_with_production(
    root: Path,
    model: Pipeline,
    manifest: DataManifest,
    training: pd.DataFrame,
    threshold: float,
    baseline_version: str,
) -> tuple[pd.DataFrame, Evaluation]:
    validation = load_development_window(root, "validation", manifest=manifest)
    if any(set(training[key]) & set(validation[key]) for key in ("row_id", "feature_group_id")):
        raise IntegrityError("Candidate training data overlap with external Validation")
    baseline = load_registered_pipeline(MODEL_NAME, baseline_version)
    return validation, evaluate_models(baseline, model, validation, threshold)
