"""Настройки мониторинга и контролируемого отбора Current."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from src.config import SCHEMA_VERSION
from src.schema import FEATURE_COLUMNS

DRIFT_DATA = Path("data/drift")
DRIFT_REPORTS = Path("reports/drift")
DRIFT_FIGURES = Path("reports/figures/drift")
SCENARIOS = ("no_drift", "contact_drift")


@dataclass(frozen=True)
class DriftConfig:
    schema_version: str
    dataset_fingerprint: str
    psi_threshold: float
    numeric_bins: int
    epsilon: float
    smoothing: str
    minimum_window_size: int
    monitored_features: tuple[str, ...]
    scenario_size: int
    seed: int
    drift_unknown_share: float
    minimum_class_count: int
    diagnostic_seeds: tuple[int, ...]

    def psi_settings(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "psi_threshold": self.psi_threshold,
            "numeric_bins": self.numeric_bins,
            "epsilon": self.epsilon,
            "smoothing": self.smoothing,
            "minimum_window_size": self.minimum_window_size,
            "monitored_features": list(self.monitored_features),
        }


def read_drift_config(root: Path) -> DriftConfig:
    try:
        values = json.loads((root / "config/drift.json").read_bytes())
        features = tuple(values.pop("monitored_features"))
        seeds = tuple(values.pop("diagnostic_seeds"))
        config = DriftConfig(monitored_features=features, diagnostic_seeds=seeds, **values)
        if (
            config.schema_version != SCHEMA_VERSION
            or config.monitored_features != FEATURE_COLUMNS
            or config.smoothing != "replace_zero_share_then_normalize"
            or not 0 < config.epsilon < 1
            or not math.isfinite(config.psi_threshold)
            or config.psi_threshold < 0
            or type(config.numeric_bins) is not int
            or config.numeric_bins < 2
            or type(config.minimum_window_size) is not int
            or type(config.scenario_size) is not int
            or not 0 < config.minimum_window_size <= config.scenario_size
            or not 0 < config.drift_unknown_share < 1
            or type(config.minimum_class_count) is not int
            or not 0 < config.minimum_class_count <= config.scenario_size // 2
            or any(type(seed) is not int or seed < 0 for seed in (config.seed, *seeds))
            or not seeds
            or len(set(seeds)) != len(seeds)
            or config.seed in seeds
        ):
            raise ValueError("Invalid drift settings")
    except (TypeError, AttributeError, KeyError) as exc:
        raise ValueError("Invalid drift configuration format") from exc
    return config
