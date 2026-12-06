"""Тесты расчёта метрик, SRM, кластерного permutation test, bootstrap и графиков."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ab_evaluation_figures import generate_evaluation_figures
from src.ab_statistics import (
    business_interpretation,
    cluster_bootstrap,
    cluster_permutation_test,
    compute_group_metrics,
    compute_traffic_and_srm,
    secondary_statistical_tests,
)


def _known_ab_dataframe() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    # Группа A: 200 кластеров по 1 наблюдению: TP=10, FP=20, FN=20, TN=150
    for i in range(200):
        if i < 10:
            y, prob = 1, 0.8
        elif i < 30:
            y, prob = 0, 0.7
        elif i < 50:
            y, prob = 1, 0.2
        else:
            y, prob = 0, 0.1
        rows.append(
            {
                "row_id": f"r-a-{i}",
                "assignment_unit_id": f"u-a-{i}",
                "assigned_group": "A",
                "y": y,
                "probability_yes": prob,
                "prediction": 1 if prob >= 0.5 else 0,
            }
        )
    # Группа B: 200 кластеров: TP=24, FP=6, FN=6, TN=164 (явно лучше F1)
    for i in range(200):
        if i < 24:
            y, prob = 1, 0.9
        elif i < 30:
            y, prob = 0, 0.65
        elif i < 36:
            y, prob = 1, 0.25
        else:
            y, prob = 0, 0.05
        rows.append(
            {
                "row_id": f"r-b-{i}",
                "assignment_unit_id": f"u-b-{i}",
                "assigned_group": "B",
                "y": y,
                "probability_yes": prob,
                "prediction": 1 if prob >= 0.5 else 0,
            }
        )
    return pd.DataFrame(rows)


def test_metrics_known_values_and_undefined_case() -> None:
    df = _known_ab_dataframe()
    res = compute_group_metrics(df, threshold=0.5)
    # A: TP=10, FP=20, FN=20 -> F1 = 20 / (20+20+20) = 1/3
    assert res["model_a"]["confusion_matrix"] == [[150, 20], [20, 10]]
    assert abs(float(res["model_a"]["f1"]) - (1.0 / 3.0)) < 1e-12
    # B: TP=24, FP=6, FN=6 -> F1 = 48 / (48+6+6) = 0.8
    assert res["model_b"]["confusion_matrix"] == [[164, 6], [6, 24]]
    assert abs(float(res["model_b"]["f1"]) - 0.8) < 1e-12
    assert abs(float(res["delta_f1"]) - (0.8 - 1.0 / 3.0)) < 1e-12

    # Одноклассовая группа A -> roc_auc = None + explanation
    only_zero = df.copy()
    only_zero.loc[only_zero["assigned_group"] == "A", "y"] = 0
    undef = compute_group_metrics(only_zero, threshold=0.5)
    assert undef["model_a"]["roc_auc"] is None
    roc_row = next(r for r in undef["comparison"] if r["metric"] == "roc_auc")
    assert roc_row["abs_diff"] is None
    assert "undefined" in str(roc_row["note"]).lower()


def test_srm_permutation_bootstrap_reproducibility_and_figures(tmp_path: Path) -> None:
    df = _known_ab_dataframe()
    traffic, srm = compute_traffic_and_srm(df, expected_weight_a=50, srm_alpha=0.001)
    assert traffic["disjoint_assignment_units"] is True
    assert srm["srm_detected"] is False
    assert srm["p_value"] == 1.0

    # Перекос 180/20 -> SRM обнаруживается
    skewed = pd.concat(
        [
            df.loc[df["assigned_group"] == "A"].iloc[:180],
            df.loc[df["assigned_group"] == "B"].iloc[:20],
        ]
    )
    _, skewed_srm = compute_traffic_and_srm(skewed, expected_weight_a=50, srm_alpha=0.001)
    assert skewed_srm["srm_detected"] is True

    perm1 = cluster_permutation_test(df, n_permutations=1000, seed=42)
    perm2 = cluster_permutation_test(df, n_permutations=1000, seed=42)
    assert perm1["p_value"] == perm2["p_value"]
    assert perm1["p_value"] < 0.01

    boot1 = cluster_bootstrap(df, n_bootstrap=1000, confidence_level=0.95, seed=42)
    boot2 = cluster_bootstrap(df, n_bootstrap=1000, confidence_level=0.95, seed=42)
    assert boot1["ci_low"] == boot2["ci_low"]
    assert boot1["ci_high"] == boot2["ci_high"]
    assert boot1["ci_low"] < perm1["observed_delta_f1"] < boot1["ci_high"]
    assert boot1["ci_low"] > 0.0

    sec = secondary_statistical_tests(df)
    assert len(sec) == 3

    metrics_summary = compute_group_metrics(df)
    biz = business_interpretation(df, metrics_summary)
    assert "conversion" not in str(biz["groups"]).lower()

    fig_dir = tmp_path / "figs"
    figs = generate_evaluation_figures(
        df=df,
        traffic=traffic,
        metrics_summary=metrics_summary,
        perm_result=perm1,
        boot_result=boot1,
        release_decision={
            "experiment_id": "unit-stat-test",
            "production_version": "1",
            "candidate_version": "2",
            "verdict": "promote",
            "promote_allowed": True,
            "checks": {"f1_gain_meets_min_threshold": True},
            "reasons": ["Test promote"],
        },
        output_dir=fig_dir,
    )
    assert len(figs) == 10
    assert all(p.is_file() and p.stat().st_size > 1000 for p in figs)
