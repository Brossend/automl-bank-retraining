"""Графики выбора модели и сравнения A/B на Validation."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from src.candidate import Evaluation
from src.data_figures import encode_figure


def candidate_figures(
    leaderboard: pd.DataFrame, result: Evaluation, labels: pd.Series
) -> dict[str, bytes]:
    matplotlib.use("Agg")
    figures = {}
    figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    bars = ax.barh(leaderboard["Model"], leaderboard["F1"], color="#245c88")
    ax.bar_label(bars, fmt="%.4f", padding=5)
    ax.margins(x=0.22)
    ax.invert_yaxis()
    ax.set_xlabel("F1 класса yes · групповая CV")
    figures["leaderboard_f1.png"] = encode_figure(figure)

    figure, ax = plt.subplots(figsize=(8, 5.2), layout="constrained")
    positions = np.arange(len(result.baseline.scores))
    for index, (name, scores) in enumerate(
        (("Production A", result.baseline.scores), ("Кандидат B", result.candidate.scores))
    ):
        ax.barh(positions + (index - 0.5) * 0.35, list(scores.values()), 0.35, label=name)
    ax.set_yticks(positions, list(result.baseline.scores))
    ax.set(xlim=(0, 1), title="Validation")
    ax.invert_yaxis()
    figure.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    figures["validation_comparison.png"] = encode_figure(figure)

    figure, ax = plt.subplots(figsize=(5.3, 4.5), layout="constrained")
    ConfusionMatrixDisplay(
        np.asarray(result.candidate.confusion_matrix), display_labels=("no", "yes")
    ).plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
    ax.set(xlabel="Прогноз", ylabel="Факт", title="Кандидат B · Validation")
    figures["candidate_confusion_matrix.png"] = encode_figure(figure)

    for name, display in (("roc", RocCurveDisplay), ("precision_recall", PrecisionRecallDisplay)):
        figure, ax = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
        display.from_predictions(labels, result.a_probability, name="Production A", ax=ax)
        display.from_predictions(labels, result.b_probability, name="Кандидат B", ax=ax)
        ax.set_title("Validation")
        ax.grid(alpha=0.18)
        figures[f"{name}.png"] = encode_figure(figure)
    return figures
