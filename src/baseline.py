"""Воспроизводимое обучение и локальная сериализация базовой модели."""

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from src.data import load_development_window, window_counts
from src.download_data import write_atomic
from src.integrity import DataManifest, IntegrityError, read_manifest
from src.metrics import CLASS_ORDER, Quality, decisions, evaluate, probability_yes
from src.schema import CATEGORIES, FEATURE_COLUMNS, NUMERIC_RANGES

LOGGER = logging.getLogger(__name__)
CONFIG_PATH = Path("config/baseline.json")
MODEL_DIR = Path("models/baseline")
REPORT_DIR = Path("reports/baseline")
FIGURE_DIR = Path("reports/figures/baseline")
MODEL_PATH = MODEL_DIR / "model.joblib"
PREPROCESSING = "numeric-passthrough-cat-onehot-ignore-v1"
EXPECTED_WINDOWS = {
    "historical_train": {"rows": 18082, "no": 15983, "yes": 2099},
    "validation": {"rows": 4525, "no": 3991, "yes": 534},
}


@dataclass(frozen=True)
class BaselineData:
    train: pd.DataFrame
    validation: pd.DataFrame
    manifest: DataManifest


@dataclass(frozen=True)
class BaselineResult:
    model: Pipeline
    folds: list[dict[str, Any]]
    cv: dict[str, dict[str, float | None]]
    train: Quality
    validation: Quality
    validation_probability: NDArray[np.float64]
    fit_seconds: float
    total_seconds: float


def read_config(root: Path) -> dict[str, Any]:
    config = json.loads((root / CONFIG_PATH).read_bytes())
    if (
        config["algorithm"] != "ExtraTreesClassifier"
        or config["threshold"] != 0.5
        or config["estimator"]["n_jobs"] != 1
        or config["cv"] != {"n_splits": 5, "shuffle": True, "random_state": 42}
    ):
        raise ValueError("Unexpected baseline configuration")
    return dict(config)


def load_baseline_data(root: Path) -> BaselineData:
    manifest = read_manifest(root)
    windows = {
        name: load_development_window(root, name, manifest=manifest) for name in EXPECTED_WINDOWS
    }
    for name, frame in windows.items():
        if window_counts(frame) != EXPECTED_WINDOWS[name]:
            raise IntegrityError(f"Unexpected baseline dataset counts for {name}")
    train, validation = windows.values()
    for key in ("row_id", "feature_group_id"):
        if set(train[key]) & set(validation[key]):
            raise IntegrityError(f"Historical Train and Validation overlap by {key}")
    return BaselineData(train, validation, manifest)


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result: pd.DataFrame = frame.loc[:, list(FEATURE_COLUMNS)]
    return result


def build_pipeline(estimator: dict[str, Any]) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("numeric", "passthrough", list(NUMERIC_RANGES)),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORIES)),
        ],
        n_jobs=1,
    )
    return Pipeline(
        [("preprocessing", preprocessor), ("classifier", ExtraTreesClassifier(**estimator))]
    )


def cv_folds(
    train: pd.DataFrame, settings: dict[str, Any]
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    groups = train["feature_group_id"]
    # Factorization preserves the order of the first occurrence of groups.
    codes, _ = pd.factorize(groups, sort=False)
    for fit, check in StratifiedGroupKFold(**settings).split(
        feature_frame(train), train["y"], codes
    ):
        if set(groups.iloc[fit]) & set(groups.iloc[check]):
            raise IntegrityError("Feature groups overlap within CV fold")
        if set(train["y"].iloc[fit]) != set(CLASS_ORDER) or set(train["y"].iloc[check]) != set(
            CLASS_ORDER
        ):
            raise IntegrityError("Both classes must be present in both halves of every CV fold")
        yield fit, check


def train_baseline(data: BaselineData, config: dict[str, Any]) -> BaselineResult:
    start = time.perf_counter()
    x, y = feature_frame(data.train), data.train["y"]
    threshold = config["threshold"]
    folds: list[dict[str, Any]] = []
    fit_time = 0.0
    with threadpool_limits(limits=1):
        for number, (fit, check) in enumerate(cv_folds(data.train, config["cv"]), start=1):
            model = build_pipeline(config["estimator"])
            fit_start = time.perf_counter()
            model.fit(x.iloc[fit], y.iloc[fit])
            fit_time += time.perf_counter() - fit_start
            quality = evaluate(y.iloc[check], probability_yes(model, x.iloc[check]), threshold)
            folds.append(
                {
                    "fold": number,
                    "train_rows": len(fit),
                    "validation_rows": len(check),
                    "validation_yes": int(y.iloc[check].sum()),
                    **quality.document(),
                }
            )
            LOGGER.info("CV fold %d: F1=%s", number, quality.scores["f1"])
        model = build_pipeline(config["estimator"])
        fit_start = time.perf_counter()
        model.fit(x, y)
        fit_time += time.perf_counter() - fit_start
        validation_probability = probability_yes(model, feature_frame(data.validation))
        train_quality = evaluate(y, probability_yes(model, x), threshold)
        validation_quality = evaluate(data.validation["y"], validation_probability, threshold)

    cv = {}
    for name in validation_quality.scores:
        values = [fold[name] for fold in folds if fold[name] is not None]
        cv[name] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=0)) if values else None,
            "defined_folds": len(values),
        }
    return BaselineResult(
        model,
        folds,
        cv,
        train_quality,
        validation_quality,
        validation_probability,
        fit_time,
        time.perf_counter() - start,
    )


def assert_predictions(
    expected: Pipeline, actual: Pipeline, examples: pd.DataFrame, threshold: float = 0.5
) -> None:
    if tuple(actual.classes_) != CLASS_ORDER or tuple(expected.classes_) != CLASS_ORDER:
        raise ValueError("Unexpected model class order. Expected [0, 1]")
    np.testing.assert_array_equal(expected.predict(examples), actual.predict(examples))
    before = probability_yes(expected, examples)
    after = probability_yes(actual, examples)
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(decisions(before, threshold), decisions(after, threshold))


def save_pipeline(
    model: Pipeline, path: Path, examples: pd.DataFrame, threshold: float = 0.5
) -> None:
    with TemporaryDirectory() as directory:
        candidate = Path(directory) / path.name
        joblib.dump(model, candidate, compress=3)
        loaded = joblib.load(candidate)
        assert_predictions(model, loaded, examples, threshold)
        write_atomic(path, candidate.read_bytes())
