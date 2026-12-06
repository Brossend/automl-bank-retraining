import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from conftest import make_csv

from src.data import prepare_records
from src.drift_config import DRIFT_DATA, SCENARIOS, DriftConfig, read_drift_config
from src.drift_reference import (
    PROFILE_PATH,
    REFERENCE_CSV,
    build_profile,
    compare_window,
    load_profile,
)
from src.drift_scenarios import (
    POOL_CSV,
    check_disjoint,
    contact_counts,
    load_current,
    save_scenarios,
    select_scenarios,
    verify_scenarios,
)
from src.integrity import DataManifest, IntegrityError, fingerprint
from src.monitor_drift import check_window
from src.prepare_data import csv_bytes, json_bytes
from src.schema import FEATURE_COLUMNS, RAW_COLUMNS, read_raw_csv


@pytest.fixture
def inputs(
    tmp_path: Path, raw_rows: list[list[str]]
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    DriftConfig,
    DataManifest,
]:
    rows = [row.copy() for row in raw_rows[:150]]
    for index, row in enumerate(rows):
        row[RAW_COLUMNS.index("contact")] = ("cellular", "telephone", "unknown")[(index // 2) % 3]
    duplicate = rows[35].copy()
    duplicate[RAW_COLUMNS.index("duration")] = "312"
    duplicate[-1] = "no"
    csv_fingerprint = "3" * 64
    records, _ = prepare_records(read_raw_csv(make_csv([*rows, duplicate])), csv_fingerprint)
    reference, pool = records.iloc[:30], records.iloc[30:]
    config = replace(
        read_drift_config(Path.cwd()),
        scenario_size=24,
        minimum_window_size=20,
        minimum_class_count=2,
        diagnostic_seeds=(43, 44),
    )
    manifest = DataManifest(
        tmp_path,
        config.dataset_fingerprint,
        csv_fingerprint,
        {REFERENCE_CSV: "a" * 64, POOL_CSV: "b" * 64},
        {"reference": {"rows": 30, "no": 15, "yes": 15}},
    )
    return reference, pool, config, manifest


def test_scenarios_are_deterministic_disjoint_and_keep_labels(
    inputs: tuple[pd.DataFrame, pd.DataFrame, DriftConfig, DataManifest],
) -> None:
    ref, pool, config, _ = inputs
    scenarios = select_scenarios(ref, pool, config)
    repeated = select_scenarios(ref, pool, config)
    for name in SCENARIOS:
        pd.testing.assert_frame_equal(scenarios[name], repeated[name])
        assert len(scenarios[name]) == config.scenario_size
    check_disjoint(scenarios["no_drift"], scenarios["contact_drift"])
    assert contact_counts(scenarios["no_drift"])["unknown"] == 8
    assert contact_counts(scenarios["contact_drift"])["unknown"] == 14
    invalid = scenarios["contact_drift"].copy()
    invalid.iloc[0, invalid.columns.get_loc("y")] ^= 1
    with pytest.raises(IntegrityError, match="source rows"):
        verify_scenarios(pool, {**scenarios, "contact_drift": invalid}, config)
    with pytest.raises(IntegrityError, match="overlap"):
        select_scenarios(ref, pd.concat([pool, ref]), config)


def test_profile_reproducibility_checksum_and_compatibility(
    tmp_path: Path,
    inputs: tuple[pd.DataFrame, pd.DataFrame, DriftConfig, DataManifest],
) -> None:
    reference, pool, config, manifest = inputs
    frame = reference.loc[:, list(FEATURE_COLUMNS)]
    profile = build_profile(frame, config, manifest)
    assert profile == build_profile(frame.copy(), config, manifest)
    expected = tmp_path / PROFILE_PATH
    expected.parent.mkdir(parents=True)
    expected.write_bytes(json_bytes(profile.document()))
    assert load_profile(tmp_path, config, manifest) == profile
    for result in compare_window(profile, pool.loc[:, list(FEATURE_COLUMNS)], config):
        assert sum(bucket.current_count for bucket in result.buckets) == len(pool)
        assert sum(bucket.reference_count for bucket in result.buckets) == len(reference)
    with pytest.raises(IntegrityError, match="approved manifest or PSI configuration"):
        load_profile(tmp_path, replace(config, epsilon=0.001), manifest)
    with pytest.raises(IntegrityError, match="approved manifest or PSI configuration"):
        load_profile(tmp_path, config, replace(manifest, fingerprint="other"))
    contents = profile.document()
    contents["profile_fingerprint"] = "wrong"
    expected.write_bytes(json_bytes(contents))
    with pytest.raises(IntegrityError, match="fingerprint"):
        load_profile(tmp_path, config, manifest)
    invalid = json.loads(json_bytes(profile.document()))
    invalid.pop("profile_fingerprint")
    invalid["features"]["pdays"]["buckets"]["sentinel"] = 0
    expected.write_bytes(json_bytes({**invalid, "profile_fingerprint": fingerprint(invalid)}))
    with pytest.raises(IntegrityError, match="Invalid Reference Profile bins for pdays"):
        load_profile(tmp_path, config, manifest)


def test_monitor_does_not_read_labels_or_holdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inputs: tuple[pd.DataFrame, pd.DataFrame, DriftConfig, DataManifest],
) -> None:
    ref, pool, config, manifest = inputs
    save_scenarios(tmp_path, ref, pool, config, manifest)
    for name in SCENARIOS:
        labels = tmp_path / DRIFT_DATA / name / "current_labels.csv"
        rows = pd.read_csv(labels)
        assert list(rows.columns) == ["row_id", "y"]
        assert rows["y"].tolist() == pool.set_index("row_id").loc[rows["row_id"], "y"].tolist()
        labels.unlink()
    reference = build_profile(ref.loc[:, list(FEATURE_COLUMNS)], config, manifest)
    original_read = Path.read_bytes

    def checked_read(path: Path, *args: Any, **kwargs: Any) -> bytes:
        assert "holdout" not in path.parts and path.name != "current_labels.csv"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", checked_read)
    result = check_window(tmp_path, "no_drift", config, manifest, reference)
    assert len(result.features) == len(FEATURE_COLUMNS)
    with pytest.raises(IntegrityError, match="not a permitted Current"):
        load_current(tmp_path, "blocked", config, manifest, tmp_path / "data/holdout/ab.csv")

    external = tmp_path / "external.csv"
    external.write_bytes(csv_bytes(pool.iloc[:22].loc[:, list(FEATURE_COLUMNS)]))
    unlabelled = check_window(tmp_path, "live", config, manifest, reference, external)
    assert unlabelled.class_diagnostics is None and unlabelled.summary["current_size"] == 22
    for rows in (0, 10):
        external.write_bytes(csv_bytes(pool.iloc[:rows].loc[:, list(FEATURE_COLUMNS)]))
        with pytest.raises(IntegrityError, match="non-empty|minimum"):
            check_window(tmp_path, "live", config, manifest, reference, external)


def test_current_csv_and_manifest_tampering(
    tmp_path: Path,
    inputs: tuple[pd.DataFrame, pd.DataFrame, DriftConfig, DataManifest],
) -> None:
    ref, pool, config, manifest = inputs
    save_scenarios(tmp_path, ref, pool, config, manifest)
    directory = tmp_path / DRIFT_DATA / "no_drift"
    features = directory / "current_features.csv"
    features.write_bytes(features.read_bytes() + b"changed")
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        load_current(tmp_path, "no_drift", config, manifest)
    scenario = directory / "scenario_manifest.json"
    contents = json.loads(scenario.read_bytes())
    del contents["window_fingerprint"]
    contents["dataset_fingerprint"] = "other"
    scenario.write_bytes(json_bytes({**contents, "window_fingerprint": fingerprint(contents)}))
    with pytest.raises(IntegrityError, match="accepted inputs"):
        load_current(tmp_path, "no_drift", config, manifest)
