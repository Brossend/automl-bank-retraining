"""Статистический анализ результатов независимого A/B-эксперимента."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats  # type: ignore[import-untyped]

from src.metrics import CLASS_ORDER, evaluate


def compute_traffic_and_srm(
    df: pd.DataFrame,
    *,
    expected_weight_a: int = 50,
    srm_alpha: float = 0.001,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Рассчитать распределение трафика по строкам и единицам назначения и проверить SRM."""
    frame_a = df.loc[df["assigned_group"] == "A"]
    frame_b = df.loc[df["assigned_group"] == "B"]
    units_a = set(frame_a["assignment_unit_id"].astype(str))
    units_b = set(frame_b["assignment_unit_id"].astype(str))
    overlap = units_a & units_b

    unit_sizes = df.groupby("assignment_unit_id").size()
    multi_row_units = int((unit_sizes > 1).sum())
    total_units = len(units_a) + len(units_b)
    total_rows = len(df)

    p_expected = expected_weight_a / 100.0
    binom_units = stats.binomtest(
        k=len(units_a),
        n=total_units,
        p=p_expected,
        alternative="two-sided",
    )
    binom_rows = stats.binomtest(
        k=len(frame_a),
        n=total_rows,
        p=p_expected,
        alternative="two-sided",
    )

    y_a = frame_a["y"].astype(int)
    y_b = frame_b["y"].astype(int)
    pos_a = int((y_a == 1).sum())
    neg_a = int((y_a == 0).sum())
    pos_b = int((y_b == 1).sum())
    neg_b = int((y_b == 0).sum())
    _, class_balance_p = stats.fisher_exact([[neg_a, pos_a], [neg_b, pos_b]])

    traffic = {
        "total_rows": total_rows,
        "total_assignment_units": total_units,
        "multi_row_assignment_units": multi_row_units,
        "overlapping_assignment_units": len(overlap),
        "disjoint_assignment_units": len(overlap) == 0,
        "rows": {
            "A": len(frame_a),
            "B": len(frame_b),
            "share_A": len(frame_a) / total_rows if total_rows else None,
            "share_B": len(frame_b) / total_rows if total_rows else None,
        },
        "assignment_units": {
            "A": len(units_a),
            "B": len(units_b),
            "share_A": len(units_a) / total_units if total_units else None,
            "share_B": len(units_b) / total_units if total_units else None,
        },
        "class_distribution": {
            "A": {
                "no": neg_a,
                "yes": pos_a,
                "positive_rate": pos_a / len(frame_a) if len(frame_a) else None,
            },
            "B": {
                "no": neg_b,
                "yes": pos_b,
                "positive_rate": pos_b / len(frame_b) if len(frame_b) else None,
            },
            "diagnostic_class_balance_fisher_p_value": float(class_balance_p),
        },
    }
    srm = {
        "method": "two_sided_exact_binomial_test",
        "unit": "feature_group_id",
        "expected_probability_A": p_expected,
        "observed_A_units": len(units_a),
        "observed_B_units": len(units_b),
        "total_units": total_units,
        "srm_alpha": srm_alpha,
        "p_value": float(binom_units.pvalue),
        "srm_detected": bool(binom_units.pvalue < srm_alpha) or bool(overlap),
        "row_level_diagnostic_binomial": {
            "observed_A_rows": len(frame_a),
            "observed_B_rows": len(frame_b),
            "total_rows": total_rows,
            "p_value": float(binom_rows.pvalue),
        },
    }
    return traffic, srm


def compute_group_metrics(df: pd.DataFrame, *, threshold: float = 0.5) -> dict[str, Any]:
    """Рассчитать метрики A и B через src.metrics.evaluate с таблицей сравнения."""
    frame_a = df.loc[df["assigned_group"] == "A"]
    frame_b = df.loc[df["assigned_group"] == "B"]
    qual_a = evaluate(
        frame_a["y"].to_numpy(), frame_a["probability_yes"].to_numpy(dtype=float), threshold
    )
    qual_b = evaluate(
        frame_b["y"].to_numpy(), frame_b["probability_yes"].to_numpy(dtype=float), threshold
    )

    comparison: list[dict[str, Any]] = []
    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    )
    for name in metric_names:
        val_a = qual_a.scores[name]
        val_b = qual_b.scores[name]
        abs_diff = (val_b - val_a) if (val_a is not None and val_b is not None) else None
        rel_diff = (
            (abs_diff / val_a)
            if (abs_diff is not None and val_a is not None and val_a != 0.0)
            else None
        )
        note = None
        if val_a is None or val_b is None:
            note = "Metric undefined due to zero denominator or single-class sample"
        elif val_a == 0.0:
            note = "Relative change undefined because baseline metric A equals 0"
        comparison.append(
            {
                "metric": name,
                "model_a": val_a,
                "model_b": val_b,
                "abs_diff": abs_diff,
                "rel_change": rel_diff,
                "note": note,
            }
        )

    return {
        "class_order": list(CLASS_ORDER),
        "model_a": {**qual_a.document(), "n_rows": len(frame_a)},
        "model_b": {**qual_b.document(), "n_rows": len(frame_b)},
        "comparison": comparison,
        "delta_f1": (
            (qual_b.scores["f1"] - qual_a.scores["f1"])
            if (qual_a.scores["f1"] is not None and qual_b.scores["f1"] is not None)
            else None
        ),
        "delta_roc_auc": (
            (qual_b.scores["roc_auc"] - qual_a.scores["roc_auc"])
            if (qual_a.scores["roc_auc"] is not None and qual_b.scores["roc_auc"] is not None)
            else None
        ),
    }


def _cluster_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Агрегировать TP, FP, FN, TN и размер по каждому уникальному feature_group_id."""
    y = df["y"].to_numpy(dtype=np.int64)
    p = df["prediction"].to_numpy(dtype=np.int64)
    work = pd.DataFrame(
        {
            "assignment_unit_id": df["assignment_unit_id"].astype(str),
            "assigned_group": df["assigned_group"].astype(str),
            "tp": ((y == 1) & (p == 1)).astype(np.int64),
            "fp": ((y == 0) & (p == 1)).astype(np.int64),
            "fn": ((y == 1) & (p == 0)).astype(np.int64),
            "tn": ((y == 0) & (p == 0)).astype(np.int64),
            "n_rows": np.ones(len(df), dtype=np.int64),
        }
    )
    grouped = work.groupby(
        ["assignment_unit_id", "assigned_group"], sort=True, as_index=False
    ).sum()
    return grouped


def _f1_array(tp: NDArray[Any], fp: NDArray[Any], fn: NDArray[Any]) -> NDArray[np.float64]:
    denom = 2 * tp + fp + fn
    return np.asarray(
        np.where(denom > 0, (2.0 * tp) / np.where(denom > 0, denom, 1), np.nan),
        dtype=np.float64,
    )


def cluster_permutation_test(
    df: pd.DataFrame,
    *,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Двусторонний кластерный permutation test разницы F1 на уровне feature_group_id."""
    clusters = _cluster_aggregates(df)
    if (clusters["assigned_group"] == "A").sum() == 0 or (
        clusters["assigned_group"] == "B"
    ).sum() == 0:
        raise ValueError("Both groups A and B must have at least one assignment unit")

    is_a = (clusters["assigned_group"] == "A").to_numpy()
    n_a = int(is_a.sum())
    n_total = len(clusters)

    tp = clusters["tp"].to_numpy(dtype=np.int64)
    fp = clusters["fp"].to_numpy(dtype=np.int64)
    fn = clusters["fn"].to_numpy(dtype=np.int64)

    obs_f1_a = float(_f1_array(tp[is_a].sum(), fp[is_a].sum(), fn[is_a].sum()))
    obs_f1_b = float(_f1_array(tp[~is_a].sum(), fp[~is_a].sum(), fn[~is_a].sum()))
    obs_delta = obs_f1_b - obs_f1_a

    total_tp = int(tp.sum())
    total_fp = int(fp.sum())
    total_fn = int(fn.sum())

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_permutations, dtype=np.float64)
    indices = np.arange(n_total, dtype=np.int64)
    for i in range(n_permutations):
        chosen_a = rng.choice(indices, size=n_a, replace=False)
        tp_a = int(tp[chosen_a].sum())
        fp_a = int(fp[chosen_a].sum())
        fn_a = int(fn[chosen_a].sum())
        tp_b = total_tp - tp_a
        fp_b = total_fp - fp_a
        fn_b = total_fn - fn_a
        f1_a = float(_f1_array(np.array(tp_a), np.array(fp_a), np.array(fn_a)))
        f1_b = float(_f1_array(np.array(tp_b), np.array(fp_b), np.array(fn_b)))
        deltas[i] = f1_b - f1_a

    valid = np.isfinite(deltas)
    extreme = int(np.sum(np.abs(deltas[valid]) >= abs(obs_delta)))
    p_value = (1.0 + extreme) / (int(valid.sum()) + 1.0)
    return {
        "method": "two_sided_cluster_permutation_test",
        "unit": "feature_group_id",
        "null_hypothesis": (
            "Model B has no different effect from model A on observed predictions under the "
            "feature_group_id randomization scheme"
        ),
        "n_permutations": n_permutations,
        "valid_permutations": int(valid.sum()),
        "seed": seed,
        "observed_f1_a": obs_f1_a,
        "observed_f1_b": obs_f1_b,
        "observed_delta_f1": obs_delta,
        "extreme_count": extreme,
        "p_value": float(p_value),
        "permutation_deltas": deltas.tolist(),
    }


def cluster_bootstrap(
    df: pd.DataFrame,
    *,
    n_bootstrap: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
    batch_size: int = 1000,
) -> dict[str, Any]:
    """Кластерный percentile bootstrap на уровне feature_group_id для F1_A, F1_B и delta_F1."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    clusters = _cluster_aggregates(df)
    part_a = clusters.loc[clusters["assigned_group"] == "A"]
    part_b = clusters.loc[clusters["assigned_group"] == "B"]
    if part_a.empty or part_b.empty:
        raise ValueError("Both groups A and B must have at least one assignment unit")

    rng = np.random.default_rng(seed)

    def _resample_f1(part: pd.DataFrame) -> NDArray[np.float64]:
        tp_v = part["tp"].to_numpy(dtype=np.float64)
        fp_v = part["fp"].to_numpy(dtype=np.float64)
        fn_v = part["fn"].to_numpy(dtype=np.float64)
        n = len(part)
        probs = np.full(n, 1.0 / n, dtype=np.float64)
        chunks: list[NDArray[np.float64]] = []
        remaining = n_bootstrap
        while remaining > 0:
            step = min(batch_size, remaining)
            counts = rng.multinomial(n, probs, size=step)
            tp_s = counts @ tp_v
            fp_s = counts @ fp_v
            fn_s = counts @ fn_v
            chunks.append(_f1_array(tp_s, fp_s, fn_s))
            remaining -= step
        return np.concatenate(chunks)

    f1_a_boot = _resample_f1(part_a)
    f1_b_boot = _resample_f1(part_b)
    delta_boot = f1_b_boot - f1_a_boot
    valid = np.isfinite(delta_boot)
    valid_deltas = delta_boot[valid]

    alpha = 1.0 - confidence_level
    ci_low, ci_high = np.percentile(
        valid_deltas, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    return {
        "method": "cluster_percentile_bootstrap",
        "unit": "feature_group_id",
        "n_bootstrap": n_bootstrap,
        "valid_bootstrap": int(valid.sum()),
        "confidence_level": confidence_level,
        "seed": seed,
        "f1_a_mean": float(np.nanmean(f1_a_boot)),
        "f1_b_mean": float(np.nanmean(f1_b_boot)),
        "delta_f1_mean": float(np.mean(valid_deltas)),
        "delta_f1_std": float(np.std(valid_deltas, ddof=1)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "bootstrap_deltas": valid_deltas.tolist(),
    }


def secondary_statistical_tests(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Вторичные диагностические тесты (не заменяют первичный permutation test по delta_F1)."""
    clusters = _cluster_aggregates(df)
    clusters["acc"] = (clusters["tp"] + clusters["tn"]) / clusters["n_rows"]
    acc_a = clusters.loc[clusters["assigned_group"] == "A", "acc"].to_numpy(dtype=float)
    acc_b = clusters.loc[clusters["assigned_group"] == "B", "acc"].to_numpy(dtype=float)
    t_stat, welch_p = stats.ttest_ind(acc_b, acc_a, equal_var=False)

    # Одностроковые кластеры feature_group_id для chi-square/Fisher без нарушения независимости.
    singletons = clusters.loc[clusters["n_rows"] == 1].copy()
    singletons["correct"] = singletons["tp"] + singletons["tn"]
    s_a = singletons.loc[singletons["assigned_group"] == "A"]
    s_b = singletons.loc[singletons["assigned_group"] == "B"]
    s_table = [
        [int(s_a["correct"].sum()), int(len(s_a) - int(s_a["correct"].sum()))],
        [int(s_b["correct"].sum()), int(len(s_b) - int(s_b["correct"].sum()))],
    ]
    chi2_s, chi2_s_p, _, expected_s = stats.chi2_contingency(s_table)
    _, fisher_s_p = stats.fisher_exact(s_table)

    # Диагностический тест на уровне строк (при n_rows > 1 строки в кластере зависимы).
    correct_row = (df["y"].to_numpy(dtype=int) == df["prediction"].to_numpy(dtype=int)).astype(int)
    row_a = correct_row[df["assigned_group"].to_numpy() == "A"]
    row_b = correct_row[df["assigned_group"].to_numpy() == "B"]
    r_table = [
        [int(row_a.sum()), int(len(row_a) - int(row_a.sum()))],
        [int(row_b.sum()), int(len(row_b) - int(row_b.sum()))],
    ]
    chi2_r, chi2_r_p, _, expected_r = stats.chi2_contingency(r_table)
    _, fisher_r_p = stats.fisher_exact(r_table)

    return [
        {
            "test": "Welch t-test (cluster accuracy)",
            "scope": "independent feature_group_id units",
            "hypothesis": "Equal mean per-cluster prediction accuracy between B and A",
            "statistic": float(t_stat),
            "p_value": float(welch_p),
            "limitation": "Evaluates overall accuracy across imbalanced classes, not primary F1",
        },
        {
            "test": "Chi-square / Fisher exact (single-row units)",
            "scope": (
                f"independent single-row feature_group_id units "
                f"(n={len(singletons)}/{len(clusters)})"
            ),
            "hypothesis": "Equal error rate in independent single-observation units",
            "contingency_table": s_table,
            "chi2_statistic": float(chi2_s),
            "chi2_p_value": float(chi2_s_p),
            "fisher_p_value": float(fisher_s_p),
            "min_expected_freq": float(np.min(expected_s)),
            "limitation": "Excludes multi-row clusters and tests accuracy rather than F1",
        },
        {
            "test": "Diagnostic row-level Chi-square / Fisher exact",
            "scope": "all individual rows (diagnostic only)",
            "hypothesis": "Equal row-level accuracy ignoring within-cluster dependence",
            "contingency_table": r_table,
            "chi2_statistic": float(chi2_r),
            "chi2_p_value": float(chi2_r_p),
            "fisher_p_value": float(fisher_r_p),
            "min_expected_freq": float(np.min(expected_r)),
            "limitation": (
                "Rows sharing feature_group_id are clustered; row-level independence is approximate"
            ),
        },
    ]


def business_interpretation(
    df: pd.DataFrame,
    metrics_summary: dict[str, Any],
    *,
    contact_cost_rub: float = 50.0,
    subscription_value_rub: float = 1500.0,
) -> dict[str, Any]:
    """Бизнес-интерпретация без отождествления доли прогнозов с реальной конверсией."""
    groups: dict[str, Any] = {}
    for group in ("A", "B"):
        sub = df.loc[df["assigned_group"] == group]
        y = sub["y"].to_numpy(dtype=int)
        pred = sub["prediction"].to_numpy(dtype=int)
        n = len(sub)
        tp = int(((y == 1) & (pred == 1)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        contacts = tp + fp
        pos = tp + fn
        groups[group] = {
            "n_observations": n,
            "observed_positives": pos,
            "observed_positive_rate": pos / n if n else 0.0,
            "predicted_positive_count": contacts,
            "predicted_positive_rate": contacts / n if n else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": tp / contacts if contacts else None,
            "recall": tp / pos if pos else None,
            "per_1000_observations": {
                "potential_contacts": 1000.0 * contacts / n if n else 0.0,
                "detected_positives_tp": 1000.0 * tp / n if n else 0.0,
                "false_positives_fp": 1000.0 * fp / n if n else 0.0,
                "missed_positives_fn": 1000.0 * fn / n if n else 0.0,
                "illustrative_net_value_rub": (
                    1000.0 * (tp * subscription_value_rub - contacts * contact_cost_rub) / n
                    if n
                    else 0.0
                ),
            },
        }
    return {
        "metrics_delta_f1": metrics_summary["delta_f1"],
        "groups": groups,
        "illustrative_assumptions": {
            "note": (
                "Illustrative cost-benefit scenario only; not measured revenue or causal conversion"
            ),
            "contact_cost_rub": contact_cost_rub,
            "subscription_value_rub": subscription_value_rub,
        },
        "methodological_limitations": [
            "Historical replay instead of a live prospective randomized bank campaign",
            "Absence of true client_id; randomization relies on feature_group_id",
            "StratifiedGroupKFold split simulates shift rather than true calendar deployment time",
            "Production model A hyperparameters were historically selected on a subsampled dataset",
            "Limited statistical power on 6785 holdout rows (+0.02..+0.05 F1 effects may be noisy)",
            "Transition from A to B alters algorithm, training window, and preprocessing together",
            "No empirical proof yet of generalization to unseen future drifting campaigns",
        ],
    }
