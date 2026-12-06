"""Переобучение разрешает только актуальное и проверяемое решение PSI."""

import json
from dataclasses import dataclass
from pathlib import Path

from src.drift_config import DRIFT_REPORTS, SCENARIOS
from src.drift_decision import make_decision
from src.drift_reference import compare_window, load_profile
from src.drift_scenarios import CurrentWindow, load_current
from src.integrity import DataManifest, IntegrityError, fingerprint
from src.monitor_drift import read_inputs


@dataclass(frozen=True)
class Trigger:
    manifest: DataManifest
    current: CurrentWindow
    decision: dict[str, object]
    expected_check_id: str


def verify_trigger(
    root: Path,
    scenario: str,
    expected_check_id: str,
    decision_path: Path | None = None,
) -> Trigger:
    if scenario not in SCENARIOS:
        raise IntegrityError("Only prepared drift scenarios can trigger retraining")
    if decision_path is None:
        path = root / DRIFT_REPORTS / scenario / "decision.json"
    else:
        path = (
            (root / decision_path).resolve()
            if not decision_path.is_absolute()
            else decision_path.resolve()
        )
        if not path.is_relative_to(root.resolve()):
            raise IntegrityError("Decision path escapes project root")
    try:
        result = json.loads(path.read_bytes())
        if not isinstance(result, dict):
            raise TypeError("Expected an object")
        if result.pop("check_id", None) != expected_check_id:
            raise IntegrityError("Monitoring check_id is stale or unexpected")
        if result.get("scenario") != scenario or result.get("status") not in (
            "ok_no_drift",
            "ok_drift",
        ):
            raise IntegrityError("Expected a successful monitoring decision for this scenario")
    except (OSError, UnicodeError, TypeError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"Invalid monitoring decision: {exc}") from exc
    config, manifest = read_inputs(root)
    profile = load_profile(root, config, manifest)
    current = load_current(root, scenario, config, manifest)
    recalculated = make_decision(
        scenario,
        profile,
        current,
        config,
        compare_window(profile, current.features, config),
    )
    if fingerprint(result) != fingerprint(recalculated):
        raise IntegrityError(
            "Monitoring decision differs from verified data, profile or PSI result"
        )
    return Trigger(manifest, current, recalculated, expected_check_id)
