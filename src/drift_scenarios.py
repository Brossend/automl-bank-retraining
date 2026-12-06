"""Воспроизводимый отбор целых групп из New Data Pool."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.data import window_counts
from src.download_data import sha256, write_atomic
from src.drift_config import DRIFT_DATA, SCENARIOS, DriftConfig
from src.drift_reference import validated_features
from src.integrity import DataManifest, IntegrityError, fingerprint, validate_counts
from src.prepare_data import csv_bytes, json_bytes
from src.schema import CATEGORIES, ID_COLUMNS, feature_group_ids, read_csv_frame

POOL_CSV = (PROCESSED_DIR / "new_data_pool.csv").as_posix()
ALGORITHM = "largest-remainder quotas; randomized whole-group greedy without replacement"
CONTACT = CATEGORIES["contact"]


@dataclass(frozen=True)
class CurrentWindow:
    features: pd.DataFrame
    fingerprint: str
    diagnostics: dict[str, Any] | None = None
    identifiers: pd.DataFrame | None = None
    files: dict[str, str] | None = None


def contact_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {category: int(frame["contact"].eq(category).sum()) for category in CONTACT}


def reference_shares(reference: pd.DataFrame) -> dict[str, float]:
    return {
        category: count / len(reference) for category, count in contact_counts(reference).items()
    }


def contact_targets(reference: pd.DataFrame, unknown_share: float) -> dict[str, dict[str, float]]:
    starting = reference_shares(reference)
    other = sum(starting[category] for category in CONTACT if category != "unknown")
    if not other:
        raise IntegrityError("Reference lacks a known contact category for proportional sampling")
    drift = {
        category: unknown_share if category == "unknown" else (1 - unknown_share) * share / other
        for category, share in starting.items()
    }
    return dict(zip(SCENARIOS, (starting, drift), strict=True))


def category_quotas(shares: dict[str, float], size: int) -> dict[str, int]:
    expected = {category: size * shares[category] for category in CONTACT}
    quotas = {category: int(count) for category, count in expected.items()}
    remainder = size - sum(quotas.values())
    order = sorted(CONTACT, key=lambda category: -(expected[category] - quotas[category]))
    for category in order[:remainder]:
        quotas[category] += 1
    return quotas


def sample_groups(
    pool: pd.DataFrame, quotas: dict[str, int], rng: np.random.Generator
) -> pd.DataFrame:
    selected: list[str] = []
    for category, quota in quotas.items():
        groups = (
            pool.loc[pool["contact"].eq(category)].groupby("feature_group_id", sort=False).size()
        )
        remaining = quota
        for position in rng.permutation(len(groups)):
            if remaining == 0:
                break
            size = int(groups.iloc[position])
            if size <= remaining:
                selected.append(str(groups.index[position]))
                remaining -= size
    return pool.loc[pool["feature_group_id"].isin(selected)].copy()


def check_disjoint(first: pd.DataFrame, second: pd.DataFrame) -> None:
    for column in ID_COLUMNS:
        if set(first[column]) & set(second[column]):
            raise IntegrityError(f"Windows overlap by {column}")


def verify_scenarios(
    pool: pd.DataFrame, selected: dict[str, pd.DataFrame], config: DriftConfig
) -> None:
    check_disjoint(*(selected[name] for name in SCENARIOS))
    for name, rows in selected.items():
        expected = pool.loc[pool["feature_group_id"].isin(rows["feature_group_id"])]
        try:
            pd.testing.assert_frame_equal(expected, rows)
        except AssertionError as exc:
            raise IntegrityError(
                f"{name} differs from its source rows or group membership"
            ) from exc
        counts = window_counts(rows)
        if (
            len(rows) < config.minimum_window_size
            or min(counts["no"], counts["yes"]) < config.minimum_class_count
        ):
            raise IntegrityError(
                f"Insufficient rows or observed labels in scenario {name}: {counts}"
            )


def select_scenarios(
    reference: pd.DataFrame, pool: pd.DataFrame, config: DriftConfig
) -> dict[str, pd.DataFrame]:
    check_disjoint(reference, pool)
    targets = contact_targets(reference, config.drift_unknown_share)
    random = np.random.default_rng(config.seed)
    remaining = pool
    windows = {}
    for scenario in SCENARIOS:
        rows = sample_groups(
            remaining, category_quotas(targets[scenario], config.scenario_size), random
        )
        windows[scenario] = rows
        remaining = remaining.loc[~remaining["feature_group_id"].isin(rows["feature_group_id"])]
    verify_scenarios(pool, windows, config)
    return windows


def save_scenarios(
    root: Path,
    reference: pd.DataFrame,
    pool: pd.DataFrame,
    config: DriftConfig,
    manifest: DataManifest,
) -> None:
    windows = select_scenarios(reference, pool, config)
    targets = contact_targets(reference, config.drift_unknown_share)
    for name, frame in windows.items():
        destination = root / DRIFT_DATA / name
        features = csv_bytes(frame.loc[:, [*ID_COLUMNS, *config.monitored_features]])
        labels = csv_bytes(frame.loc[:, ["row_id", "y"]])
        params = scenario_parameters(config, targets[name])
        actual = contact_counts(frame)
        body = {
            "scenario": name,
            "schema_version": config.schema_version,
            "dataset_fingerprint": manifest.fingerprint,
            "new_data_pool_sha256": manifest.files[POOL_CSV],
            **params,
            "size": len(frame),
            "contact": actual,
            "quota_shortfall": {
                category: params["target_counts"][category] - actual[category]
                for category in CONTACT
            },
            "classes": window_counts(frame),
            "reference_and_pool_disjoint": True,
            "scenarios_disjoint_by_row_and_group": True,
            "source_rows_and_labels_preserved": True,
            "files": {
                "current_features.csv": sha256(features),
                "current_labels.csv": sha256(labels),
            },
        }
        write_atomic(destination / "current_features.csv", features)
        write_atomic(destination / "current_labels.csv", labels)
        write_atomic(
            destination / "scenario_manifest.json",
            json_bytes({**body, "window_fingerprint": fingerprint(body)}),
        )


def scenario_parameters(config: DriftConfig, shares: dict[str, float]) -> dict[str, Any]:
    return {
        "seed": config.seed,
        "algorithm": ALGORITHM,
        "requested_size": config.scenario_size,
        "target_contact_shares": shares,
        "target_counts": category_quotas(shares, config.scenario_size),
        "minimum_class_count": config.minimum_class_count,
    }


def load_current(
    root: Path, name: str, config: DriftConfig, manifest: DataManifest, external: Path | None = None
) -> CurrentWindow:
    if external is not None:
        if (root / "data/holdout").resolve() in external.resolve().parents:
            raise IntegrityError("A/B holdout is not a permitted Current window")
        content = external.read_bytes()
        columns = config.monitored_features
        try:
            frame = read_csv_frame(content, columns, ",")
        except ValueError as exc:
            raise IntegrityError(
                "External Current CSV must contain exactly the model features"
            ) from exc
        identity = fingerprint(
            {"scenario": name, "schema_version": config.schema_version, "sha256": sha256(content)}
        )
        return CurrentWindow(validated_features(frame, config), identity)

    if name not in SCENARIOS:
        raise IntegrityError("Unknown prepared scenario")
    directory = root / DRIFT_DATA / name
    try:
        raw = json.loads((directory / "scenario_manifest.json").read_bytes())
        identity = raw.pop("window_fingerprint")
        if (
            identity != fingerprint(raw)
            or raw["scenario"] != name
            or raw["schema_version"] != config.schema_version
            or raw["dataset_fingerprint"] != manifest.fingerprint
            or raw["new_data_pool_sha256"] != manifest.files[POOL_CSV]
            or raw["seed"] != config.seed
            or raw["algorithm"] != ALGORITHM
            or raw["requested_size"] != config.scenario_size
            or raw["minimum_class_count"] != config.minimum_class_count
            or (
                name == "contact_drift"
                and raw["target_contact_shares"]["unknown"] != config.drift_unknown_share
            )
        ):
            raise IntegrityError(
                "Current scenario manifest differs from the accepted inputs or fingerprint"
            )
        content = (directory / "current_features.csv").read_bytes()
        if sha256(content) != raw["files"]["current_features.csv"]:
            raise IntegrityError("Current feature CSV SHA-256 mismatch")
        records = read_csv_frame(content, (*ID_COLUMNS, *config.monitored_features), ",")
        features = validated_features(records.loc[:, list(config.monitored_features)], config)
        if (
            len(records) != raw["size"]
            or contact_counts(features) != raw["contact"]
            or not records["row_id"].is_unique
            or not records["row_id"].str.fullmatch(rf"{manifest.csv_sha256}:[1-9][0-9]*").all()
            or not records["feature_group_id"].equals(feature_group_ids(features))
        ):
            raise IntegrityError("Invalid prepared Current identifiers, size or contact counts")
    except (OSError, KeyError, AttributeError, TypeError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"Invalid prepared Current scenario {name}: {exc}") from exc
    classes = validate_counts(raw.get("classes"), name)
    if classes["rows"] != len(features):
        raise IntegrityError("Scenario label diagnostics do not match the Current size")
    identifiers = records.loc[:, list(ID_COLUMNS)]
    files = {
        name: str(raw["files"][name]) for name in ("current_features.csv", "current_labels.csv")
    }
    return CurrentWindow(features, str(identity), classes, identifiers, files)
