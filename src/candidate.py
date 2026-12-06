"""Сравнение моделей и проверка исходной Production-версии."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient
from numpy import float64
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from src.baseline import feature_frame
from src.config import PROCESSED_DIR
from src.data import load_development_window
from src.download_data import sha256
from src.integrity import DataManifest, IntegrityError
from src.metrics import Quality, evaluate, probability_yes
from src.registry import ALIAS, MODEL_NAME, PRODUCTION, load_registered_pipeline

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
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    if len(versions) != 1:
        raise IntegrityError("Expected only the existing Production version of the baseline")
    model = client.get_model_version(MODEL_NAME, "1")
    champion = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    if (
        model.status != "READY"
        or model.current_stage != PRODUCTION
        or str(champion.version) != "1"
        or model.tags.get("data_fingerprint") != manifest.fingerprint
        or model.tags.get("threshold") != "0.5"
        or model.tags.get("positive_class") != "1"
        or model.tags.get("source_run_id") != model.run_id
    ):
        raise IntegrityError("Production v1, champion or baseline provenance are invalid")
    run = client.get_run(model.run_id)
    if run.data.params.get("validation_sha256") != manifest.files[VALIDATION_SHA]:
        raise IntegrityError("Production baseline and candidate must use the same Validation file")
    return {
        "name": MODEL_NAME,
        "version": "1",
        "status": model.status,
        "stage": model.current_stage,
        "champion": str(champion.version),
        "production_versions": len(versions),
        "run_id": model.run_id,
        "artifact_source": model.source,
        "tags": model.tags,
        "model_sha256": tracking_checksum(f"models:/{MODEL_NAME}/1/model.pkl"),
    }


def tracking_checksum(uri: str) -> str:
    with TemporaryDirectory() as directory:
        artifact = mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=directory)
        return sha256(Path(artifact).read_bytes())


def compare_with_production(
    root: Path, model: Pipeline, manifest: DataManifest, training: pd.DataFrame, threshold: float
) -> tuple[pd.DataFrame, Evaluation]:
    validation = load_development_window(root, "validation", manifest=manifest)
    if any(set(training[key]) & set(validation[key]) for key in ("row_id", "feature_group_id")):
        raise IntegrityError("Candidate training data overlap with external Validation")
    baseline = load_registered_pipeline(MODEL_NAME, "1")
    return validation, evaluate_models(baseline, model, validation, threshold)
