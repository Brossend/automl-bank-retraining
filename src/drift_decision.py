"""Детерминированный итог проверки для будущего Airflow."""

from src.drift import FeaturePSI, retraining_required
from src.drift_config import DriftConfig
from src.drift_reference import ReferenceProfile
from src.drift_scenarios import CurrentWindow


def decision_state(scenario: str, status: str, reason: str) -> dict[str, object]:
    return {
        "schema_version": None,
        "dataset_fingerprint": None,
        "reference_fingerprint": None,
        "current_window_fingerprint": None,
        "scenario": scenario,
        "reference_size": None,
        "current_size": None,
        "threshold": None,
        "max_psi": None,
        "drifted_features": None,
        "drifted_features_count": None,
        "retraining_required": None,
        "status": status,
        "reason": reason,
    }


def make_decision(
    scenario: str,
    profile: ReferenceProfile,
    window: CurrentWindow,
    config: DriftConfig,
    features: list[FeaturePSI],
) -> dict[str, object]:
    drift = retraining_required([result.psi for result in features], config.psi_threshold)
    exceeded = [result.feature for result in features if result.exceeds_threshold]
    return {
        "schema_version": profile.schema_version,
        "dataset_fingerprint": profile.dataset_fingerprint,
        "reference_fingerprint": profile.id,
        "current_window_fingerprint": window.fingerprint,
        "scenario": scenario,
        "reference_size": profile.reference_size,
        "current_size": len(window.features),
        "threshold": config.psi_threshold,
        "max_psi": max(result.psi for result in features),
        "drifted_features": exceeded,
        "drifted_features_count": len(exceeded),
        "retraining_required": drift,
        "status": "ok_drift" if drift else "ok_no_drift",
        "reason": "at_least_one_psi_above_threshold" if drift else "all_psi_at_or_below_threshold",
    }
