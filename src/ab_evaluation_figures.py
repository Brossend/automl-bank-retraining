"""Построение графиков статистического анализа и решения A/B-эксперимента этапа 9."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

matplotlib.use("Agg")


def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def generate_evaluation_figures(
    *,
    df: pd.DataFrame,
    traffic: dict[str, Any],
    metrics_summary: dict[str, Any],
    perm_result: dict[str, Any],
    boot_result: dict[str, Any],
    release_decision: dict[str, Any],
    output_dir: Path,
) -> list[Path]:
    """Сформировать все 10 графиков этапа 9 в reports/figures/ab/evaluation/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Распределение трафика A/B (строки и единицы назначения)
    p1 = output_dir / "traffic_distribution.png"
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    cats = ["Ожидание (50/50)", "Наблюдения (строки)", "Кластеры (feature_group_id)"]
    share_a = [
        50.0,
        100.0 * float(traffic["rows"]["share_A"]),
        100.0 * float(traffic["assignment_units"]["share_A"]),
    ]
    share_b = [100.0 - a for a in share_a]
    x = np.arange(len(cats))
    ax.bar(x, share_a, width=0.52, label="Группа A (v1 ExtraTrees)", color="#2b6cb0")
    ax.bar(x, share_b, width=0.52, bottom=share_a, label="Группа B (v2 LightGBM)", color="#ed8936")
    for idx, (va, vb) in enumerate(zip(share_a, share_b, strict=True)):
        ax.text(
            idx, va / 2, f"{va:.1f}%", ha="center", va="center", color="white", fontweight="bold"
        )
        ax.text(
            idx,
            va + vb / 2,
            f"{vb:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
    ax.set_xticks(x, cats)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Доля трафика, %")
    ax.set_title("Распределение трафика A/B (ожидание и факт)")
    ax.legend(loc="upper right")
    _save_fig(p1)
    generated.append(p1)

    # 2. Распределение целевых классов по группам
    p2 = output_dir / "target_distribution.png"
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    c_a = traffic["class_distribution"]["A"]
    c_b = traffic["class_distribution"]["B"]
    labels = ["Группа A (v1)", "Группа B (v2)"]
    no_counts = [int(c_a["no"]), int(c_b["no"])]
    yes_counts = [int(c_a["yes"]), int(c_b["yes"])]
    x2 = np.arange(2)
    w = 0.34
    ax.bar(x2 - w / 2, no_counts, width=w, label="Класс 0 (no)", color="#718096")
    ax.bar(x2 + w / 2, yes_counts, width=w, label="Класс 1 (yes)", color="#38a169")
    for idx in range(2):
        ax.text(x2[idx] - w / 2, no_counts[idx] + 40, str(no_counts[idx]), ha="center", fontsize=9)
        ax.text(
            x2[idx] + w / 2, yes_counts[idx] + 40, str(yes_counts[idx]), ha="center", fontsize=9
        )
    ax.set_xticks(x2, labels)
    ax.set_ylabel("Количество наблюдений")
    ax.set_title(
        f"Распределение классов y по группам (доля yes: "
        f"A={100 * c_a['positive_rate']:.2f}%, B={100 * c_b['positive_rate']:.2f}%)"
    )
    ax.legend()
    _save_fig(p2)
    generated.append(p2)

    # 3. Сравнение метрик моделей A и B
    p3 = output_dir / "metrics_comparison.png"
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    comp = metrics_summary["comparison"]
    m_names = [row["metric"] for row in comp]
    vals_a = [float(row["model_a"] or 0.0) for row in comp]
    vals_b = [float(row["model_b"] or 0.0) for row in comp]
    x3 = np.arange(len(m_names))
    w3 = 0.36
    ax.bar(x3 - w3 / 2, vals_a, width=w3, label="Модель A (v1 ExtraTrees)", color="#2b6cb0")
    ax.bar(x3 + w3 / 2, vals_b, width=w3, label="Модель B (v2 LightGBM)", color="#ed8936")
    for idx in range(len(m_names)):
        ax.text(
            x3[idx] - w3 / 2, vals_a[idx] + 0.015, f"{vals_a[idx]:.3f}", ha="center", fontsize=8
        )
        ax.text(
            x3[idx] + w3 / 2, vals_b[idx] + 0.015, f"{vals_b[idx]:.3f}", ha="center", fontsize=8
        )
    ax.set_xticks(x3, m_names, rotation=18)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение метрик качества на A/B holdout")
    ax.legend()
    _save_fig(p3)
    generated.append(p3)

    # 4. Матрицы ошибок A и B
    p4 = output_dir / "confusion_matrices.png"
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2))
    for ax_i, key, title in (
        (axes[0], "model_a", "Матрица ошибок A (v1)"),
        (axes[1], "model_b", "Матрица ошибок B (v2)"),
    ):
        cm = np.array(metrics_summary[key]["confusion_matrix"], dtype=int)
        ax_i.imshow(cm, cmap="Blues")
        ax_i.set_title(title)
        ax_i.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax_i.set_yticks([0, 1], ["true 0", "true 1"])
        for r in range(2):
            for c in range(2):
                color = "white" if cm[r, c] > cm.max() / 2 else "black"
                ax_i.text(c, r, str(cm[r, c]), ha="center", va="center", color=color, fontsize=11)
    _save_fig(p4)
    generated.append(p4)

    # Подготовка данных по группам для ROC и PR кривых
    frame_a = df.loc[df["assigned_group"] == "A"]
    frame_b = df.loc[df["assigned_group"] == "B"]
    y_a, prob_a = frame_a["y"].to_numpy(dtype=int), frame_a["probability_yes"].to_numpy(dtype=float)
    y_b, prob_b = frame_b["y"].to_numpy(dtype=int), frame_b["probability_yes"].to_numpy(dtype=float)

    # 5. ROC curves
    p5 = output_dir / "roc_curves.png"
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    fpr_a, tpr_a, _ = roc_curve(y_a, prob_a)
    fpr_b, tpr_b, _ = roc_curve(y_b, prob_b)
    auc_a = metrics_summary["model_a"]["roc_auc"]
    auc_b = metrics_summary["model_b"]["roc_auc"]
    ax.plot(fpr_a, tpr_a, label=f"Модель A (AUC={auc_a:.4f})", color="#2b6cb0", lw=2)
    ax.plot(fpr_b, tpr_b, label=f"Модель B (AUC={auc_b:.4f})", color="#ed8936", lw=2)
    ax.plot([0, 1], [0, 1], "--", color="#a0aec0", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-кривые моделей A и B (A/B holdout)")
    ax.legend(loc="lower right")
    _save_fig(p5)
    generated.append(p5)

    # 6. Precision-Recall curves
    p6 = output_dir / "pr_curves.png"
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    pr_a, rc_a, _ = precision_recall_curve(y_a, prob_a)
    pr_b, rc_b, _ = precision_recall_curve(y_b, prob_b)
    ap_a = metrics_summary["model_a"]["average_precision"]
    ap_b = metrics_summary["model_b"]["average_precision"]
    ax.plot(rc_a, pr_a, label=f"Модель A (AP={ap_a:.4f})", color="#2b6cb0", lw=2)
    ax.plot(rc_b, pr_b, label=f"Модель B (AP={ap_b:.4f})", color="#ed8936", lw=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall кривые моделей A и B")
    ax.legend(loc="upper right")
    _save_fig(p6)
    generated.append(p6)

    # 7. Кластерное bootstrap-распределение delta F1
    p7 = output_dir / "bootstrap_delta_f1.png"
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    b_deltas = np.asarray(boot_result["bootstrap_deltas"], dtype=float)
    obs_delta = float(perm_result["observed_delta_f1"])
    ci_low = float(boot_result["ci_low"])
    ci_high = float(boot_result["ci_high"])
    ax.hist(b_deltas, bins=45, color="#4299e1", alpha=0.82, edgecolor="white")
    ax.axvline(0.0, color="#2d3748", linestyle="--", lw=1.5, label="0 (равенство)")
    ax.axvline(0.02, color="#805ad5", linestyle=":", lw=1.8, label="Порог выпуска (+0.02)")
    ax.axvline(obs_delta, color="#dd6b20", lw=2.2, label=f"Наблюдаемая ΔF1={obs_delta:+.4f}")
    ax.axvline(
        ci_low,
        color="#e53e3e",
        linestyle="-.",
        lw=1.5,
        label=f"95% CI [{ci_low:+.4f}; {ci_high:+.4f}]",
    )
    ax.axvline(ci_high, color="#e53e3e", linestyle="-.", lw=1.5)
    ax.set_xlabel("ΔF1 = F1_B - F1_A")
    ax.set_ylabel("Частота")
    ax.set_title("Кластерный bootstrap для ΔF1 (10 000 повторов)")
    ax.legend(fontsize=8)
    _save_fig(p7)
    generated.append(p7)

    # 8. Доверительный интервал delta F1
    p8 = output_dir / "delta_f1_confidence_interval.png"
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.errorbar(
        [obs_delta],
        [0],
        xerr=[[obs_delta - ci_low], [ci_high - obs_delta]],
        fmt="o",
        color="#2b6cb0",
        ecolor="#e53e3e",
        elinewidth=3,
        capsize=8,
        markersize=8,
        label=f"ΔF1 = {obs_delta:+.4f}, 95% ДИ [{ci_low:+.4f}; {ci_high:+.4f}]",
    )
    ax.axvline(0.0, color="#2d3748", linestyle="--", lw=1.5, label="Нулевой эффект (0.0)")
    ax.axvline(0.02, color="#805ad5", linestyle=":", lw=1.8, label="Порог протокола (+0.02)")
    ax.set_yticks([])
    ax.set_xlabel("ΔF1 = F1_B - F1_A")
    ax.set_title("95% доверительный интервал разницы F1")
    ax.legend(loc="upper right", fontsize=8.5)
    _save_fig(p8)
    generated.append(p8)

    # 9. Permutation-распределение тестовой статистики
    p9 = output_dir / "permutation_delta_f1.png"
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    p_deltas = np.asarray(perm_result["permutation_deltas"], dtype=float)
    pval = float(perm_result["p_value"])
    ax.hist(p_deltas, bins=45, color="#38b2ac", alpha=0.82, edgecolor="white")
    ax.axvline(obs_delta, color="#c53030", lw=2.2, label=f"Наблюдаемая ΔF1={obs_delta:+.4f}")
    ax.axvline(
        -obs_delta,
        color="#c53030",
        lw=1.6,
        linestyle="--",
        label=f"Симметричная -|ΔF1| (p={pval:.4f})",
    )
    ax.set_xlabel("Перестановочная ΔF1 при H0")
    ax.set_ylabel("Частота")
    ax.set_title("Кластерный permutation test для ΔF1 (10 000 перестановок)")
    ax.legend(fontsize=8.5)
    _save_fig(p9)
    generated.append(p9)

    # 10. Итоговое решение о выпуске
    p10 = output_dir / "release_decision_summary.png"
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.axis("off")
    checks = release_decision["checks"]
    verdict = str(release_decision["verdict"])
    lines = [
        f"Итоговое решение: {verdict.upper()} "
        f"(promote_allowed={release_decision['promote_allowed']})",
        f"Эксперимент: {release_decision['experiment_id']} | "
        f"Модели: A=v{release_decision['production_version']}, "
        f"B=v{release_decision['candidate_version']}",
        "",
        "Проверка критериев протокола:",
    ]
    for name, ok in checks.items():
        mark = "[PASS]" if ok else "[FAIL]"
        lines.append(f"  {mark} {name}")
    lines.append("")
    lines.append("Причины:")
    for r in release_decision["reasons"]:
        lines.append(f"  - {r}")
    text = "\n".join(lines)
    bg = "#ebf8ff" if verdict == "promote" else "#fff5f5"
    edge = "#3182ce" if verdict == "promote" else "#e53e3e"
    ax.text(
        0.02,
        0.96,
        text,
        va="top",
        ha="left",
        family="monospace",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": bg, "edgecolor": edge, "linewidth": 1.6},
    )
    ax.set_title("Сводка проверки критериев выпуска кандидата")
    _save_fig(p10)
    generated.append(p10)

    return generated
