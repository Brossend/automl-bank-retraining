"""Предварительная оценка мощности по агрегатам Validation."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

N_AB = 6785
SIMULATIONS = 20_000
SEED = 42
Z_95 = 1.959963984540054
EFFECTS = (0.02, 0.03, 0.05, 0.10)


def expected_f1(prevalence: float, tpr: float, fpr: float) -> float:
    return 2 * prevalence * tpr / (prevalence * (1 + tpr) + (1 - prevalence) * fpr)


def candidate_rates(
    prevalence: float, tpr: float, fpr: float, effect: float, scenario: str
) -> tuple[float, float]:
    baseline = expected_f1(prevalence, tpr, fpr)

    def solve_tpr(target: float, false_positive_rate: float) -> float:
        return (
            target
            * (prevalence + (1 - prevalence) * false_positive_rate)
            / (prevalence * (2 - target))
        )

    target = baseline + effect
    if scenario == "recall_only":
        return solve_tpr(target, fpr), fpr
    if scenario == "fpr_only":
        new_tpr = tpr
    elif scenario == "mixed":
        new_tpr = solve_tpr(baseline + effect / 2, fpr)
    else:
        raise ValueError(f"Unknown power scenario: {scenario}")
    new_fpr = prevalence * (2 * new_tpr / target - (1 + new_tpr)) / (1 - prevalence)
    return new_tpr, new_fpr


def simulate_arm(
    rng: np.random.Generator, size: int, loss: float, prevalence: float, tpr: float, fpr: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    observed = rng.binomial(size, 1 - loss, size=SIMULATIONS)
    yes = rng.binomial(observed, prevalence)
    tp = rng.binomial(yes, tpr).astype(float)
    fp = rng.binomial(observed - yes, fpr).astype(float)
    errors = fp + yes - tp
    denominator = 2 * tp + errors
    with np.errstate(divide="ignore", invalid="ignore"):
        score = 2 * tp / denominator
        # Multinomial delta-method variance with sample counts substituted for probabilities.
        variance = 4 * tp * errors * (tp + errors) / denominator**4
    return score, variance


def power_report(matrix: list[list[int]]) -> dict[str, Any]:
    (tn, fp), (fn, tp) = matrix
    tpr, fpr = tp / (tp + fn), fp / (fp + tn)
    prevalence = (tp + fn) / (tn + fp + fn + tp)
    rates = {"low": 0.08, "validation": prevalence, "audit_ab": 865 / N_AB, "high": 0.16}
    sizes = (N_AB // 2, N_AB - N_AB // 2)
    rng = np.random.default_rng(SEED)
    scenarios = []
    for label, share in rates.items():
        for loss in (0.0, 0.10, 0.20):
            a_score, a_var = simulate_arm(rng, sizes[0], loss, share, tpr, fpr)
            null_score, null_var = simulate_arm(rng, sizes[1], loss, share, tpr, fpr)
            null_detection = (null_score - a_score > Z_95 * np.sqrt(a_var + null_var)).mean()
            for effect in EFFECTS:
                for scenario in ("recall_only", "fpr_only", "mixed"):
                    new_tpr, new_fpr = candidate_rates(share, tpr, fpr, effect, scenario)
                    feasible = 0 <= new_tpr <= 1 and 0 <= new_fpr <= 1
                    power = None
                    if feasible:
                        b_score, b_var = simulate_arm(rng, sizes[1], loss, share, new_tpr, new_fpr)
                        power = float((b_score - a_score > Z_95 * np.sqrt(a_var + b_var)).mean())
                    scenarios.append(
                        {
                            "prevalence_scenario": label,
                            "prevalence": share,
                            "label_loss": loss,
                            "expected_positives": [size * share * (1 - loss) for size in sizes],
                            "delta_f1": effect,
                            "effect_mechanism": scenario,
                            "candidate_tpr": new_tpr,
                            "candidate_fpr": new_fpr,
                            "feasible": feasible,
                            "power": power,
                            "null_positive_rate": float(null_detection),
                        }
                    )
    return {
        "method": "Binomial simulation of independent arms; two-sided 95% Wald CI "
        "with multinomial delta-method variance; success if lower bound > 0",
        "label_loss_assumption": "independent of arm, label and prediction",
        "n_arm": sizes,
        "simulations_per_scenario": SIMULATIONS,
        "seed": SEED,
        "validation": {
            "tpr": tpr,
            "fpr": fpr,
            "prevalence": prevalence,
            "f1": expected_f1(prevalence, tpr, fpr),
        },
        "scenarios": scenarios,
    }
