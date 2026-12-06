"""Графики качества ExtraTrees на Validation и сравнение с Train."""

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from src.baseline import FIGURE_DIR, BaselineResult
from src.data_figures import encode_figure


def quality_figures(result: BaselineResult, labels: Any) -> dict[Path, bytes]:
    matplotlib.use("Agg")
    figures = {}
    figure, ax = plt.subplots(figsize=(5.3, 4.5), layout="constrained")
    ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(result.validation.confusion_matrix),
        display_labels=("no", "yes"),
    ).plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
    ax.set(xlabel="Прогноз", ylabel="Факт", title="Validation")
    figures[FIGURE_DIR / "confusion_matrix.png"] = encode_figure(figure)

    for name, display in (
        ("roc_curve", RocCurveDisplay),
        ("precision_recall", PrecisionRecallDisplay),
    ):
        figure, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
        display.from_predictions(labels, result.validation_probability, name="ExtraTrees A", ax=ax)
        ax.set_title("Validation")
        ax.grid(alpha=0.18)
        if name == "roc_curve":
            ax.plot((0, 1), (0, 1), linestyle="--", linewidth=1, color="#66727e")
        figures[FIGURE_DIR / f"{name}.png"] = encode_figure(figure)

    figure, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    names = list(result.validation.scores)
    for offset, (label, quality, color) in enumerate(
        (
            ("Historical Train", result.train, "#245c88"),
            ("Validation", result.validation, "#248575"),
        )
    ):
        ax.barh(
            [index + (offset - 0.5) * 0.35 for index in range(len(names))],
            [quality.scores[name] for name in names],
            height=0.35,
            label=label,
            color=color,
        )
    ax.set_yticks(range(len(names)), labels=names)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    figure.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    figures[FIGURE_DIR / "train_validation.png"] = encode_figure(figure)
    return figures
