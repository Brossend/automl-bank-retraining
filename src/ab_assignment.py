"""Детерминированное распределение запросов между моделями A и B на основе SHA-256."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from src.ab_config import ABConfigError, ExperimentConfig

TOTAL_BUCKETS = 10_000


@dataclass(frozen=True)
class GroupAssignment:
    group: str
    bucket: int
    model_version: str
    model_run_id: str
    model_sha256: str
    threshold: float


def compute_bucket(experiment_id: str, assignment_seed: int, assignment_unit_id: str) -> int:
    """Compute a deterministic bucket in [0, 9999] via SHA-256."""
    if not experiment_id or not assignment_unit_id:
        raise ABConfigError("experiment_id and assignment_unit_id must be non-empty")
    payload = f"{experiment_id}\0{assignment_seed}\0{assignment_unit_id}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % TOTAL_BUCKETS


def assign_group(
    config: ExperimentConfig, assignment_unit_id: str, *, persisted_group: str | None = None
) -> GroupAssignment:
    bucket = compute_bucket(config.experiment_id, config.assignment_seed, assignment_unit_id)
    cutoff = config.traffic_weight_a * (TOTAL_BUCKETS // 100)
    group = persisted_group if persisted_group is not None else ("A" if bucket < cutoff else "B")
    if group == "A":
        return GroupAssignment(
            group="A",
            bucket=bucket,
            model_version=config.production_version,
            model_run_id=config.production_run_id,
            model_sha256=config.production_sha256,
            threshold=config.threshold_a,
        )
    return GroupAssignment(
        group="B",
        bucket=bucket,
        model_version=config.candidate_version,
        model_run_id=config.candidate_run_id,
        model_sha256=config.candidate_sha256,
        threshold=config.threshold_b,
    )
