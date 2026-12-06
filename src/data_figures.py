"""Графики подготовки данных с агрегированными показателями A/B."""

from io import BytesIO
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from src.config import FIGURES_DIR
from src.schema import CATEGORIES, NUMERIC_RANGES

WINDOW_NAMES = {
    "historical_train": "Historical Train",
    "reference": "Reference",
    "new_data_pool": "New Data Pool",
    "validation": "Validation",
    "ab_test": "A/B Test",
}
COLORS = ("#245c88", "#248575", "#bd512e", "#76459b", "#66727e")


def encode_figure(figure: Figure) -> bytes:
    try:
        output = BytesIO()
        figure.savefig(output, format="png", dpi=145)
        return output.getvalue()
    finally:
        plt.close(figure)


def data_figures(
    counts: dict[str, dict[str, int]], development: dict[str, pd.DataFrame]
) -> dict[Path, bytes]:
    matplotlib.use("Agg")
    totals = [sum(values[label] for values in counts.values()) for label in ("no", "yes")]
    names = [WINDOW_NAMES[name] for name in counts]
    sizes = [values["rows"] for values in counts.values()]
    positive_shares = [100 * values["yes"] / values["rows"] for values in counts.values()]
    figures = {}
    selected = (
        ("target_distribution", ["no (0)", "yes (1)"], totals, "Записей", "{:,.0f}"),
        ("window_sizes", names, sizes, "Записей", "{:,.0f}"),
        ("window_positive_shares", names, positive_shares, "Доля yes, %", "{:.2f}%"),
    )
    for filename, labels, values, axis_label, value_format in selected:
        figure, ax = plt.subplots(figsize=(8.0, 3.2), layout="constrained")
        bars = ax.barh(labels, values, color=COLORS[: len(labels)])
        ax.bar_label(bars, labels=[value_format.format(value) for value in values], padding=5)
        ax.margins(x=0.20)
        ax.invert_yaxis()
        ax.set_xlabel(axis_label)
        figures[FIGURES_DIR / f"{filename}.png"] = encode_figure(figure)

    figure, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey=True, layout="constrained")
    for name, ax in zip(NUMERIC_RANGES, axes.flat, strict=True):
        for color, (window, frame) in zip(
            COLORS[: len(development)], development.items(), strict=True
        ):
            frequency = frame[name].value_counts().sort_index()
            ax.step(
                frequency.index,
                frequency.cumsum() / len(frame),
                where="post",
                label=WINDOW_NAMES[window],
                color=color,
            )
        if name in ("balance", "pdays", "previous", "campaign"):
            ax.set_xscale("symlog")
        if name == "balance":
            ax.set_xticks([-10_000, -100, 0, 100, 10_000, 100_000])
        if name == "pdays":
            ax.set_xticks([-1, 1, 10, 100, 1000], labels=["−1", "1", "10", "100", "1000"])
        ax.set_title(name)
        ax.grid(alpha=0.18)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    figure.supylabel("Накопленная доля записей")
    figures[FIGURES_DIR / "numeric_distributions.png"] = encode_figure(figure)

    figure, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    positions = list(range(len(CATEGORIES)))
    width = 0.19
    for index, (window, frame) in enumerate(development.items()):
        ax.bar(
            [position + (index - 1.5) * width for position in positions],
            [100 * frame[name].eq("unknown").mean() for name in CATEGORIES],
            width=width,
            color=COLORS[index],
            label=WINDOW_NAMES[window],
        )
    ax.set_xticks(positions, list(CATEGORIES), rotation=25, ha="right")
    ax.set_ylabel("Доля unknown, %")
    ax.legend(ncols=2)
    figures[FIGURES_DIR / "unknown_shares.png"] = encode_figure(figure)
    return figures
