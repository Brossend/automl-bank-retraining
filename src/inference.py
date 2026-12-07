"""Строгий контракт инференса базовой модели."""

import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import mlflow
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from src.metrics import decisions, probability_yes
from src.registry import MODEL_NAME, load_registered_pipeline
from src.schema import prediction_frame

LOCAL_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


class Prediction(TypedDict):
    prediction: int
    probability_yes: float


def predict(model: Pipeline, payload: Mapping[str, object], threshold: float) -> Prediction:
    probability = probability_yes(model, prediction_frame(payload))
    return {
        "prediction": int(decisions(probability, threshold)[0]),
        "probability_yes": float(probability[0]),
    }


def predict_registered(
    payload: Mapping[str, object], version: str, tracking_uri: str
) -> tuple[Prediction, str, float]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    metadata = (
        client.get_model_version(MODEL_NAME, version)
        if version.isdecimal()
        else client.get_model_version_by_alias(MODEL_NAME, version)
    )
    if metadata.status != "READY":
        raise ValueError("Requested registered version is not ready")
    threshold = float(metadata.tags["threshold"])
    model = load_registered_pipeline(MODEL_NAME, metadata.version)
    return predict(model, payload, threshold), str(metadata.version), threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", required=True, help="Model version number or an alias (champion, challenger)"
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="JSON file with the 15 input features"
    )
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    )
    arguments = parser.parse_args()
    try:
        payload = json.loads(arguments.input.read_bytes())
        if not isinstance(payload, dict):
            raise ValueError("Prediction input must be a JSON object")
        prediction, version, threshold = predict_registered(
            payload, arguments.version, arguments.tracking_uri
        )
        print(json.dumps({**prediction, "model_version": version, "threshold": threshold}))
    except (ValueError, OSError, KeyError, mlflow.exceptions.MlflowException) as exc:
        parser.exit(1, f"Prediction failed: {exc}\n")


if __name__ == "__main__":
    main()
