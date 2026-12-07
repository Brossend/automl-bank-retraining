"""Команда обучения, логирования и регистрации Production-модели A."""

import argparse
import json
import logging
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.baseline import (
    CONFIG_PATH,
    FIGURE_DIR,
    MODEL_DIR,
    MODEL_PATH,
    PREPROCESSING,
    REPORT_DIR,
    BaselineData,
    BaselineResult,
    assert_predictions,
    feature_frame,
    load_baseline_data,
    read_config,
    save_pipeline,
    train_baseline,
)
from src.baseline_figures import quality_figures
from src.config import PROCESSED_DIR, SCHEMA_VERSION
from src.download_data import sha256, write_atomic
from src.inference import LOCAL_TRACKING_URI
from src.integrity import fingerprint
from src.metrics import CLASS_ORDER, POSITIVE_CLASS
from src.power import power_report
from src.prepare_data import csv_bytes, json_bytes
from src.registry import ALIAS, MODEL_NAME, register_baseline, registry_lock_path
from src.schema import FEATURE_COLUMNS, prediction_frame

LOGGER = logging.getLogger(__name__)
EXPERIMENT = "bank-marketing-baseline"
LIBRARIES = ("scikit-learn", "pandas", "numpy", "scipy", "joblib", "mlflow", "Flask")


def _resolve_git_sha(root: Path) -> str:
    env_sha = os.environ.get("GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "nogit"


def provenance(root: Path, data: BaselineData, config: dict[str, Any]) -> dict[str, Any]:
    hashes = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes())
        for path in sorted([*root.joinpath("src").glob("*.py"), root / CONFIG_PATH])
    }
    sha = _resolve_git_sha(root)
    baseline_fingerprint = fingerprint(
        {"data": data.manifest.fingerprint, "config": config, "preprocessing": PREPROCESSING}
    )
    return {
        "git_sha": sha,
        "code_fingerprint": fingerprint(hashes),
        "data_fingerprint": data.manifest.fingerprint,
        "baseline_fingerprint": baseline_fingerprint,
        "schema_version": SCHEMA_VERSION,
        "preprocessing": PREPROCESSING,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in LIBRARIES},
        "historical_train_sha256": data.manifest.files[
            (PROCESSED_DIR / "historical_train.csv").as_posix()
        ],
        "validation_sha256": data.manifest.files[(PROCESSED_DIR / "validation.csv").as_posix()],
        "train_rows": len(data.train),
        "validation_rows": len(data.validation),
        "features": FEATURE_COLUMNS,
        "class_order": CLASS_ORDER,
        "positive_class": POSITIVE_CLASS,
        "threshold": config["threshold"],
    }


def save_reports(
    root: Path,
    data: BaselineData,
    result: BaselineResult,
    metadata: dict[str, Any],
    config: dict[str, Any],
) -> None:
    save_pipeline(
        result.model, root / MODEL_PATH, feature_frame(data.validation), config["threshold"]
    )
    quality = {
        "metadata": metadata,
        "cv": result.cv,
        "folds": result.folds,
        "train": result.train.document(),
        "validation": result.validation.document(),
        "fit_seconds": result.fit_seconds,
        "total_seconds": result.total_seconds,
        "cv_std_ddof": 0,
    }
    files = {
        MODEL_DIR / "metadata.json": json_bytes(
            {**metadata, "model_sha256": sha256((root / MODEL_PATH).read_bytes())}
        ),
        REPORT_DIR / "quality.json": json_bytes(quality),
        REPORT_DIR / "cv_folds.csv": csv_bytes(
            pd.DataFrame(result.folds).drop(columns="confusion_matrix")
        ),
        REPORT_DIR / "power.json": json_bytes(power_report(result.validation.confusion_matrix)),
        REPORT_DIR / "config.json": json_bytes(config),
        **quality_figures(result, data.validation["y"]),
    }
    for path, content in files.items():
        write_atomic(root / path, content)


def log_and_register(
    root: Path,
    uri: str,
    data: BaselineData,
    result: BaselineResult,
    metadata: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = mlflow.set_experiment(EXPERIMENT)
    example = prediction_frame(json.loads((root / "config/baseline-example.json").read_bytes()))
    tags = {
        "model_role": "baseline",
        "dataset": "bank-marketing",
        "positive_class": str(POSITIVE_CLASS),
        "schema_version": SCHEMA_VERSION,
        "data_fingerprint": metadata["data_fingerprint"],
        "baseline_fingerprint": metadata["baseline_fingerprint"],
        "threshold": str(config["threshold"]),
    }
    with mlflow.start_run(
        experiment_id=experiment.experiment_id, run_name="ExtraTrees A", tags=tags
    ) as run:
        params = {
            "algorithm": config["algorithm"],
            **config["estimator"],
            **{f"cv_{name}": value for name, value in config["cv"].items()},
            **{
                name: value
                for name, value in metadata.items()
                if name not in ("dependencies", "features")
            },
            **{f"version_{name}": value for name, value in metadata["dependencies"].items()},
        }
        mlflow.log_params(params)
        scores = {
            **{
                f"cv_{name}_{stat}": summary[stat]
                for name, summary in result.cv.items()
                for stat in ("mean", "std")
            },
            **{f"train_{name}": value for name, value in result.train.scores.items()},
            **{f"validation_{name}": value for name, value in result.validation.scores.items()},
            "fit_seconds": result.fit_seconds,
            "training_evaluation_seconds": result.total_seconds,
        }
        mlflow.log_metrics({name: value for name, value in scores.items() if value is not None})
        for fold in result.folds:
            mlflow.log_metrics(
                {f"cv_fold_{name}": fold[name] for name in result.cv if fold[name] is not None},
                step=fold["fold"],
            )
        for name in ("quality.json", "cv_folds.csv", "power.json", "config.json"):
            mlflow.log_artifact(str(root / REPORT_DIR / name), artifact_path="evaluation")
        mlflow.log_artifact(str(root / MODEL_DIR / "metadata.json"), artifact_path="evaluation")
        mlflow.log_artifacts(str(root / FIGURE_DIR), artifact_path="figures")
        signature = infer_signature(example, result.model.predict(example))
        exported = mlflow.sklearn.log_model(
            result.model,
            artifact_path="model",
            signature=signature,
            input_example=example,
            pip_requirements=[
                f"{name}=={metadata['dependencies'][name]}"
                for name in LIBRARIES
                if name not in ("Flask",)
            ],
        )
        run_id = run.info.run_id

    evaluation_inputs = feature_frame(data.validation)
    assert_predictions(
        result.model, mlflow.sklearn.load_model(exported.model_uri), evaluation_inputs
    )
    registered, created = register_baseline(
        client,
        exported.model_uri,
        run_id,
        tags,
        result.model,
        evaluation_inputs,
        registry_lock_path(root),
    )
    tracking = {
        "tracking_uri": uri,
        "experiment_id": experiment.experiment_id,
        "run_id": run_id,
        "registry_source_run_id": registered.run_id,
        "name": MODEL_NAME,
        "version": str(registered.version),
        "stage": registered.current_stage,
        "status": registered.status,
        "alias": ALIAS,
        "created_version": created,
    }
    for path in (REPORT_DIR / "registry.json", REPORT_DIR / "runs" / f"{run_id}.json"):
        write_atomic(root / path, json_bytes(tracking))
    return tracking


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path.cwd(), type=Path)
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    )
    parser.add_argument(
        "--local-only", action="store_true", help="Train and save reports without MLflow"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        root = args.root.resolve()
        if platform.python_version() != "3.11.18":
            raise ValueError("Baseline training requires Python 3.11.18")
        config = read_config(root)
        data = load_baseline_data(root)
        metadata = provenance(root, data, config)
        result = train_baseline(data, config)
        save_reports(root, data, result, metadata, config)
        if not args.local_only:
            print(
                json.dumps(
                    log_and_register(root, args.tracking_uri, data, result, metadata, config)
                )
            )
        LOGGER.info(
            "Validation F1 %.6f · reports in %s", result.validation.scores["f1"], root / REPORT_DIR
        )
    except (OSError, ValueError, KeyError, mlflow.exceptions.MlflowException) as exc:
        parser.exit(1, f"Baseline training failed: {exc}\n")


if __name__ == "__main__":
    main()
