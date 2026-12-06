"""Поиск кандидата PyCaret с проверенным групповым holdout и CV."""

import json
import platform
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pycaret.classification import ClassificationExperiment
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.baseline import cv_folds
from src.data import window_counts
from src.metrics import Quality, evaluate
from src.schema import CATEGORIES, FEATURE_COLUMNS, NUMERIC_RANGES

ALGORITHMS = ("lr", "dt", "rf", "et", "gbc", "lightgbm")
EXPERIMENT = "bank-marketing-retraining"
SETUP = {
    "target": "y",
    "n_jobs": 1,
    "use_gpu": False,
    "html": False,
    "log_experiment": True,
    "log_data": False,
    "log_profile": False,
    "log_plots": False,
    "verbose": False,
    "index": True,
    "fix_imbalance": True,
    "normalize": False,
    "numeric_features": list(NUMERIC_RANGES),
    "categorical_features": list(CATEGORIES),
}


@dataclass(frozen=True)
class AutoMLConfig:
    include: tuple[str, ...]
    seed: int
    folds: int
    threshold: float
    roc_auc_tolerance: float
    cv_f1_decimals: int
    balance: str
    threads: int
    python: str
    pycaret: str
    mlflow: str

    def cv_settings(self) -> dict[str, Any]:
        return {"n_splits": self.folds, "shuffle": True, "random_state": self.seed}

    def document(self) -> dict[str, object]:
        return {
            **asdict(self),
            "setup": {**SETUP, "session_id": self.seed},
            "cv": self.cv_settings(),
            "selection": "max CV F1(yes=1), ties by include order",
        }


def read_automl_config(path: Path) -> AutoMLConfig:
    raw = json.loads(path.read_bytes())
    config = AutoMLConfig(include=tuple(raw.pop("include")), **raw)
    if config != AutoMLConfig(
        ALGORITHMS, 42, 5, 0.5, 0.02, 10, "RandomOverSampler", 1, "3.11.18", "3.3.2", "2.17.2"
    ):
        raise ValueError("AutoML configuration differs from the approved comparison protocol")
    if (platform.python_version(), version("pycaret"), version("mlflow")) != (
        config.python,
        config.pycaret,
        config.mlflow,
    ):
        raise ValueError("Unexpected Python, PyCaret or MLflow version")
    return config


class AuditedFolds(StratifiedGroupKFold):  # type: ignore[misc]
    """Передаёт PyCaret именно предварительно проверенные позиции группового CV."""

    def __init__(self, train: pd.DataFrame, config: AutoMLConfig) -> None:
        super().__init__(**config.cv_settings())
        self.expected_index: pd.Index = train.index
        self.expected_groups: pd.Series = train["feature_group_id"]
        self.expected_y: pd.Series = train["y"]
        self.positions = list(cv_folds(train, config.cv_settings()))
        self.split_calls = 0

    def split(
        self,
        X: Any,
        y: Any = None,
        groups: Any = None,  # noqa: N803
    ) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        if (
            not isinstance(X, pd.DataFrame)
            or not X.index.equals(self.expected_index)
            or not isinstance(groups, pd.Series)
            or not groups.equals(self.expected_groups)
            or not np.array_equal(y, self.expected_y)
        ):
            raise ValueError(
                "PyCaret CV rows, labels or fold_groups differ from the approved split"
            )
        self.split_calls += 1
        return iter(self.positions)


class AuditedExperiment(ClassificationExperiment):  # type: ignore[misc]
    """Копирует таблицы отдельных фолдов до pop внутри compare_models."""

    def __init__(self) -> None:
        super().__init__()
        self.fold_scores: list[pd.DataFrame] = []
        self.capture_folds = False

    def pull(self, pop: bool = False) -> pd.DataFrame:
        table: pd.DataFrame = super().pull(pop=pop)
        if (
            self.capture_folds
            and pop
            and isinstance(table, pd.DataFrame)
            and table.index.name == "Fold"
        ):
            if "Mean" in table.index and "F1" in table:
                self.fold_scores.append(table.copy())
        return table


@dataclass(frozen=True)
class AutoMLResult:
    selected: str
    finalized: Pipeline
    reloaded: Pipeline
    leaderboard: pd.DataFrame
    cv_results: pd.DataFrame
    split: dict[str, object]
    holdout: Quality
    parameters: dict[str, Any]
    training_seconds: float


def internal_split(
    combined: pd.DataFrame, config: AutoMLConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit, held = next(cv_folds(combined, config.cv_settings()))
    train = combined.iloc[fit].set_index("row_id")
    holdout = combined.iloc[held].set_index("row_id")
    if set(train.index) & set(holdout.index) or (
        set(train["feature_group_id"]) & set(holdout["feature_group_id"])
    ):
        raise ValueError("Internal train and holdout overlap")
    return train, holdout


def pycaret_frame(frame: pd.DataFrame) -> pd.DataFrame:
    # PyCaret 3.3.2 with pandas 2.1 expects object categoricals rather than StringDtype.
    result: pd.DataFrame = frame.loc[:, [*FEATURE_COLUMNS, "y"]].astype(
        dict.fromkeys(CATEGORIES, "object")
    )
    return result


def rank_models(table: pd.DataFrame, include: tuple[str, ...]) -> pd.DataFrame:
    if (
        not table.index.is_unique
        or set(table.index) != set(include)
        or not np.isfinite(table["F1"].to_numpy(dtype=float)).all()
    ):
        raise ValueError("PyCaret comparison did not return all requested models with finite F1")
    order = sorted(include, key=lambda name: -float(table.loc[name, "F1"]))
    ranked = table.loc[order].rename_axis("algorithm").reset_index()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    ranked["status"] = "finished"
    return ranked


def run_automl(
    combined: pd.DataFrame, config: AutoMLConfig, tags: dict[str, str], model_path: Path, log: Path
) -> AutoMLResult:
    start = time.perf_counter()
    train, holdout = internal_split(combined, config)
    cv = AuditedFolds(train, config)
    groups = pd.concat([train["feature_group_id"], holdout["feature_group_id"]])
    experiment = AuditedExperiment()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        experiment.setup(
            data=pycaret_frame(train),
            test_data=pycaret_frame(holdout),
            fold_strategy=cv,
            fold_groups=groups,
            fold=config.folds,
            session_id=config.seed,
            fix_imbalance_method="randomoversampler",
            experiment_name=EXPERIMENT,
            system_log=str(log),
            experiment_custom_tags={**tags, "artifact_role": "setup"},
            **SETUP,
        )
        if (
            not experiment.X_train.index.equals(train.index)
            or not experiment.X_test.index.equals(holdout.index)
            or tuple(experiment.X_train.columns) != FEATURE_COLUMNS
            or not groups.loc[experiment.X_train.index].equals(train["feature_group_id"])
            or experiment.get_config("fold_generator") is not cv
        ):
            raise ValueError("PyCaret setup changed the agreed internal split or features")
        missing = set(config.include) - set(experiment.models().index)
        if missing:
            raise ValueError(f"Requested PyCaret algorithms unavailable: {sorted(missing)}")
        experiment.remove_metric("f1")
        experiment.add_metric(
            "f1",
            "F1",
            f1_score,
            multiclass=False,
            average="binary",
            pos_label=1,
            zero_division=0,
        )
        experiment.capture_folds = True
        models = experiment.compare_models(
            include=list(config.include),
            n_select=len(config.include),
            sort="F1",
            fold=cv,
            groups=groups,
            round=config.cv_f1_decimals,
            probability_threshold=config.threshold,
            errors="raise",
            verbose=False,
            experiment_custom_tags={**tags, "artifact_role": "comparison"},
        )
        experiment.capture_folds = False
        board = rank_models(experiment.pull(), config.include)
        if cv.split_calls != len(config.include) or len(experiment.fold_scores) != len(
            config.include
        ):
            raise ValueError("PyCaret did not score each algorithm on the audited CV")
        score_frames = []
        for name, scores in zip(config.include, experiment.fold_scores, strict=True):
            expected_f1 = board.loc[board["algorithm"].eq(name), "F1"].iat[0]
            if scores.loc["Mean", "F1"] != expected_f1 or len(scores) != config.folds + 2:
                raise ValueError(f"CV scores do not align with leaderboard for {name}")
            score_frames.append(scores.reset_index().assign(algorithm=name))
        selected = str(board["algorithm"].iat[0])
        # In 3.3.2 this also unwraps the probability-threshold estimator.
        by_id = {experiment._get_model_id(model): model for model in models}
        if set(by_id) != set(config.include):
            raise ValueError("PyCaret returned a different set of estimators than its leaderboard")
        winner = by_id[selected]
        prediction = experiment.predict_model(winner, raw_score=True, round=15, verbose=False)
        if not prediction.index.equals(holdout.index):
            raise ValueError("PyCaret returned a different internal holdout")
        holdout_quality = evaluate(holdout["y"], prediction["prediction_score_1"].to_numpy(float))
        finalized = experiment.finalize_model(
            winner,
            groups=groups,
            experiment_custom_tags={**tags, "artifact_role": "finalization"},
        )
        _, saved_name = experiment.save_model(
            finalized, str(model_path.with_suffix("")), compress=3, verbose=False
        )
        if Path(saved_name) != model_path:
            raise ValueError("PyCaret did not write the expected candidate checkpoint")
        reloaded = experiment.load_model(str(model_path.with_suffix("")), verbose=False)
        if not isinstance(reloaded, Pipeline) or "balance" not in reloaded.named_steps:
            raise ValueError("Candidate checkpoint is missing the fitted preprocessing pipeline")
        classifier = reloaded.steps[-1][1].classifier_
        check_is_fitted(classifier)
        parameters = classifier.get_params(deep=False)
    finally:
        # PyCaret's setup leaves a parent run active on MLflow 2.17.
        while mlflow.active_run() is not None:
            mlflow.end_run(status="FINISHED" if "reloaded" in locals() else "FAILED")
    split = {
        "train": window_counts(train),
        "holdout": window_counts(holdout),
        "train_and_holdout_disjoint": True,
        "cv_split_calls": cv.split_calls,
        "folds": [
            {
                "fold": index,
                "train": window_counts(train.iloc[fit]),
                "validation": window_counts(train.iloc[held]),
                "disjoint_by_group": True,
            }
            for index, (fit, held) in enumerate(cv.positions, start=1)
        ],
    }
    return AutoMLResult(
        selected,
        finalized,
        reloaded,
        board,
        pd.concat(score_frames, ignore_index=True),
        split,
        holdout_quality,
        parameters,
        time.perf_counter() - start,
    )
