"""Графики PSI и распределений по зафиксированным корзинам."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from src.data_figures import encode_figure
from src.drift import FeaturePSI


def psi_figure(windows: dict[str, list[FeaturePSI]], threshold: float) -> bytes:
    matplotlib.use("Agg")
    figure, axis = plt.subplots(figsize=(10, 7), layout="constrained")
    positions = np.arange(len(next(iter(windows.values()))))
    width = 0.68 / len(windows)
    for index, (name, features) in enumerate(windows.items()):
        offset = (index - (len(windows) - 1) / 2) * width
        axis.barh(positions + offset, [item.psi for item in features], width, label=name)
    axis.axvline(
        threshold, linewidth=1.4, linestyle="--", color="#913934", label=f"Порог {threshold:g}"
    )
    axis.set_yticks(positions, [item.feature for item in next(iter(windows.values()))])
    axis.set_xlabel("Population Stability Index")
    axis.invert_yaxis()
    axis.legend()
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    return encode_figure(figure)


def distribution_figure(windows: dict[str, list[FeaturePSI]], features: list[str]) -> bytes:
    matplotlib.use("Agg")
    figure, axes = plt.subplots(
        len(features), 1, figsize=(12, 3.4 * len(features)), squeeze=False, layout="constrained"
    )
    by_name = {name: {item.feature: item for item in items} for name, items in windows.items()}
    width = 0.78 / (1 + len(windows))
    for axis, feature in zip(axes[:, 0], features, strict=True):
        reference = next(iter(by_name.values()))[feature].buckets
        x = np.arange(len(reference))
        shares = {
            "Reference": [bucket.reference_share for bucket in reference],
            **{
                name: [bucket.current_share for bucket in mapping[feature].buckets]
                for name, mapping in by_name.items()
            },
        }
        for index, (name, values) in enumerate(shares.items()):
            offset = (index - (len(shares) - 1) / 2) * width
            axis.bar(x + offset, np.asarray(values) * 100, width, label=name)
        axis.set_xticks(x, [bucket.bucket for bucket in reference], rotation=24, ha="right")
        axis.set(ylabel="Доля, %", title=feature)
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    return encode_figure(figure)
