"""Расчёт PSI и правило переобучения для фиксированных корзин."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Buckets:
    kind: str
    labels: tuple[str, ...]
    cuts: tuple[float, ...] = ()
    constant: int | None = None
    sentinel: int | None = None

    def counts(self, values: pd.Series) -> list[int]:
        if values.empty or values.isna().any():
            raise ValueError("PSI requires non-empty features without missing values")
        if self.kind == "categorical":
            if not values.isin(self.labels).all():
                raise ValueError(f"Invalid category in {values.name}")
            return [int(values.eq(label).sum()) for label in self.labels]
        regular = values if self.sentinel is None else values[values.ne(self.sentinel)]
        counts = [] if self.sentinel is None else [len(values) - len(regular)]
        if self.constant is not None:
            counts.extend(
                int(mask.sum())
                for mask in (
                    regular.lt(self.constant),
                    regular.eq(self.constant),
                    regular.gt(self.constant),
                )
            )
        else:
            positions = np.searchsorted(self.cuts, regular.to_numpy(dtype="int64"), side="left")
            counts.extend(np.bincount(positions, minlength=len(self.cuts) + 1).tolist())
        if sum(counts) != len(values) or len(counts) != len(self.labels):
            raise ValueError(f"PSI buckets do not cover all values in {values.name}")
        return counts


def numeric_buckets(values: pd.Series, bins: int, sentinel: int | None = None) -> Buckets:
    regular = values if sentinel is None else values[values.ne(sentinel)]
    prefix = () if sentinel is None else (f"={sentinel} (sentinel)",)
    if regular.empty:
        return Buckets("numeric", (*prefix, "all non-sentinel values"), sentinel=sentinel)
    lower, upper = int(regular.min()), int(regular.max())
    if lower == upper:
        return Buckets(
            "numeric",
            (*prefix, f"<{lower}", f"={lower}", f">{lower}"),
            constant=lower,
            sentinel=sentinel,
        )
    raw = np.quantile(regular.to_numpy(dtype="int64"), np.arange(1, bins) / bins, method="linear")
    cuts = tuple(sorted({float(value) for value in raw if value < upper}))
    if not cuts:
        cuts = (float(lower),)
    bounds = ["-inf", *(format(value, ".17g") for value in cuts), "+inf"]
    intervals = tuple(
        f"({left}, {right}{')' if right == '+inf' else ']'}"
        for left, right in zip(bounds[:-1], bounds[1:], strict=True)
    )
    return Buckets("numeric", (*prefix, *intervals), cuts=cuts, sentinel=sentinel)


def smoothed_shares(counts: Sequence[int], epsilon: float) -> list[float]:
    total = sum(counts)
    if not total or any(count < 0 for count in counts) or not 0 < epsilon < 1:
        raise ValueError("Invalid PSI counts or epsilon")
    shares = [count / total if count else epsilon for count in counts]
    denominator = math.fsum(shares)
    return [share / denominator for share in shares]


def psi_contributions(reference: Sequence[float], current: Sequence[float]) -> list[float]:
    return [(c - r) * math.log(c / r) for r, c in zip(reference, current, strict=True)]


@dataclass(frozen=True)
class BucketPSI:
    bucket: str
    reference_count: int
    current_count: int
    reference_share: float
    current_share: float
    reference_smoothed: float
    current_smoothed: float
    contribution: float


@dataclass(frozen=True)
class FeaturePSI:
    feature: str
    kind: str
    buckets: list[BucketPSI]
    psi: float
    exceeds_threshold: bool
    severity: str


def compare_feature(
    feature: str,
    buckets: Buckets,
    reference: list[int],
    current: list[int],
    epsilon: float,
    threshold: float,
) -> FeaturePSI:
    ref_share = smoothed_shares(reference, epsilon)
    cur_share = smoothed_shares(current, epsilon)
    contributions = psi_contributions(ref_share, cur_share)
    total = math.fsum(contributions)
    if not math.isfinite(total):
        raise ValueError(f"Non-finite PSI for {feature}")
    detail = [
        BucketPSI(label, r, c, r / sum(reference), c / sum(current), rs, cs, contribution)
        for label, r, c, rs, cs, contribution in zip(
            buckets.labels, reference, current, ref_share, cur_share, contributions, strict=True
        )
    ]
    severity = "small" if total < 0.1 else "moderate" if total <= 0.2 else "material"
    return FeaturePSI(feature, buckets.kind, detail, total, total > threshold, severity)


def retraining_required(scores: Sequence[float], threshold: float) -> bool:
    return any(score > threshold for score in scores)
