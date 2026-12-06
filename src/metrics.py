"""Единый контракт бинарной оценки Bank Marketing."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

POSITIVE_CLASS = 1
CLASS_ORDER = (0, POSITIVE_CLASS)


@dataclass(frozen=True)
class Quality:
    scores: dict[str, float | None]
    confusion_matrix: list[list[int]]

    def document(self) -> dict[str, object]:
        return {**self.scores, "confusion_matrix": self.confusion_matrix}


def probability_yes(model: Any, features: Any) -> NDArray[np.float64]:
    classes = list(model.classes_)
    if len(classes) != 2 or set(classes) != set(CLASS_ORDER):
        raise ValueError(f"Expected binary classes 0 and 1, got {classes}")
    return np.asarray(model.predict_proba(features), dtype=float)[:, classes.index(POSITIVE_CLASS)]


def decisions(probability: NDArray[np.float64], threshold: float) -> NDArray[np.int64]:
    if (
        probability.ndim != 1
        or not np.isfinite(probability).all()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Expected finite probabilities in [0, 1]")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    return (probability >= threshold).astype("int64")


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate(labels: Any, probability: NDArray[np.float64], threshold: float = 0.5) -> Quality:
    truth = np.asarray(labels)
    if truth.ndim != 1 or truth.shape != probability.shape or not np.isin(truth, CLASS_ORDER).all():
        raise ValueError("Labels must be a binary vector aligned with probabilities")
    predicted = decisions(probability, threshold)
    matrix = confusion_matrix(truth, predicted, labels=CLASS_ORDER)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    scores = {
        "accuracy": ratio(tp + tn, len(truth)),
        "balanced_accuracy": (
            (recall + specificity) / 2 if recall is not None and specificity is not None else None
        ),
        "precision": ratio(tp, tp + fp),
        "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "roc_auc": (float(roc_auc_score(truth, probability)) if tp + fn and tn + fp else None),
        "average_precision": (
            float(average_precision_score(truth, probability)) if tp + fn else None
        ),
    }
    return Quality(scores, [[tn, fp], [fn, tp]])
