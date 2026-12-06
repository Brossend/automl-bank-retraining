import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from conftest import make_csv

from src.config import PROCESSED_DIR
from src.data import prepare_records
from src.download_data import sha256
from src.drift_config import DRIFT_DATA, DRIFT_REPORTS, read_drift_config
from src.drift_decision import make_decision
from src.drift_reference import PROFILE_PATH, REFERENCE_CSV, build_profile, compare_window
from src.drift_scenarios import POOL_CSV, CurrentWindow, load_current, save_scenarios
from src.integrity import DataManifest, IntegrityError
from src.prepare_data import csv_bytes, json_bytes
from src.retraining_data import join_labelled_window, load_training_data
from src.retraining_trigger import Trigger, verify_trigger
from src.schema import FEATURE_COLUMNS, RAW_COLUMNS, read_raw_csv


@pytest.fixture
def prepared_cycle(
    tmp_path: Path, raw_rows: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> tuple[pd.DataFrame, pd.DataFrame, CurrentWindow]:
    rows = [row.copy() for row in raw_rows[:150]]
    for index, row in enumerate(rows):
        row[RAW_COLUMNS.index("contact")] = ("cellular", "telephone", "unknown")[(index // 2) % 3]
    records, _ = prepare_records(read_raw_csv(make_csv(rows)), "3" * 64)
    ref, historical, pool = records.iloc[:30], records.iloc[30:50], records.iloc[50:]
    cfg = replace(
        read_drift_config(Path.cwd()),
        scenario_size=24,
        minimum_window_size=20,
        minimum_class_count=2,
    )
    manifest = DataManifest(
        tmp_path,
        cfg.dataset_fingerprint,
        "3" * 64,
        {
            REFERENCE_CSV: "a" * 64,
            POOL_CSV: "b" * 64,
            (PROCESSED_DIR / "historical_train.csv").as_posix(): "c" * 64,
        },
        {"reference": {"rows": 30, "no": 15, "yes": 15}},
    )
    profile = build_profile(ref[list(FEATURE_COLUMNS)], cfg, manifest)
    profile_path = tmp_path / PROFILE_PATH
    profile_path.parent.mkdir(parents=True)
    profile_path.write_bytes(json_bytes(profile.document()))
    save_scenarios(tmp_path, ref, pool, cfg, manifest)
    current = load_current(tmp_path, "contact_drift", cfg, manifest)
    decision = make_decision(
        "contact_drift", profile, current, cfg, compare_window(profile, current.features, cfg)
    )
    decision_path = tmp_path / DRIFT_REPORTS / "contact_drift" / "decision.json"
    decision_path.parent.mkdir(parents=True)
    decision_path.write_bytes(json_bytes({"check_id": "now", **decision}))
    monkeypatch.setattr("src.retraining_trigger.read_inputs", lambda *_: (cfg, manifest))

    def load_window(root: Path, name: str, *, manifest: DataManifest) -> pd.DataFrame:
        assert root == tmp_path == manifest.root
        return {"historical_train": historical, "new_data_pool": pool}[name]

    monkeypatch.setattr("src.retraining_data.load_development_window", load_window)
    return historical, pool, current


def test_valid_trigger_and_reproducible_training_inputs(
    prepared_cycle: tuple[pd.DataFrame, pd.DataFrame, CurrentWindow],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    historical, pool, _ = prepared_cycle
    read_bytes = Path.read_bytes

    def protected_read(path: Path) -> bytes:
        assert "holdout" not in path.parts
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", protected_read)
    trigger = verify_trigger(tmp_path, "contact_drift", "now")
    assert trigger.decision["retraining_required"] is True
    data = load_training_data(tmp_path, "contact_drift", trigger)
    assert (
        data.training_fingerprint
        == load_training_data(tmp_path, "contact_drift", trigger).training_fingerprint
    )
    joined = data.frame.iloc[len(historical) :]
    assert joined["y"].tolist() == pool.set_index("row_id").loc[joined["row_id"], "y"].tolist()


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("check_id", "before", "check_id"),
        ("reference_fingerprint", "wrong", "differs"),
        ("current_window_fingerprint", "wrong", "differs"),
        ("dataset_fingerprint", "wrong", "differs"),
        ("threshold", 0.4, "differs"),
        ("max_psi", 0.0, "differs"),
        ("status", "error", "successful"),
        ("drifted_features", [], "differs"),
        ("retraining_required", False, "differs"),
    ],
)
def test_trigger_rejects_stale_or_inconsistent_decisions(
    prepared_cycle: tuple[pd.DataFrame, pd.DataFrame, CurrentWindow],
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    path = tmp_path / DRIFT_REPORTS / "contact_drift" / "decision.json"
    decision = json.loads(path.read_bytes())
    path.write_bytes(json_bytes({**decision, field: value}))
    with pytest.raises(IntegrityError, match=message):
        verify_trigger(tmp_path, "contact_drift", "now")


def test_corrupt_decision_and_feature_checksum(
    prepared_cycle: tuple[pd.DataFrame, pd.DataFrame, CurrentWindow],
    tmp_path: Path,
) -> None:
    path = tmp_path / DRIFT_REPORTS / "contact_drift" / "decision.json"
    decision = path.read_bytes()
    path.write_bytes(b"{")
    with pytest.raises(IntegrityError, match="Invalid monitoring decision"):
        verify_trigger(tmp_path, "contact_drift", "now")
    path.write_bytes(decision)
    features = tmp_path / DRIFT_DATA / "contact_drift" / "current_features.csv"
    features.write_bytes(features.read_bytes() + b"damaged")
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        verify_trigger(tmp_path, "contact_drift", "now")


def test_labels_are_required_and_source_validated(
    prepared_cycle: tuple[pd.DataFrame, pd.DataFrame, CurrentWindow],
    tmp_path: Path,
) -> None:
    _, _, current = prepared_cycle
    trigger = verify_trigger(tmp_path, "contact_drift", "now")
    path = tmp_path / DRIFT_DATA / "contact_drift" / "current_labels.csv"
    original = path.read_bytes()
    path.unlink()
    with pytest.raises(IntegrityError, match="labels are unavailable"):
        load_training_data(tmp_path, "contact_drift", trigger)
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        join_labelled_window(current, original + b"damaged")

    lines = original.decode().splitlines()
    for rows, message in (
        ([*lines, lines[1]], "duplicate labels"),
        (lines[:-1], "different row_id sets"),
        ([lines[0], lines[1].rsplit(",", 1)[0] + ",2", *lines[2:]], "0 or 1"),
    ):
        content = ("\n".join(rows) + "\n").encode()
        variant = replace(current, files={"current_labels.csv": sha256(content)})
        with pytest.raises(IntegrityError, match=message):
            join_labelled_window(variant, content)

    labels = join_labelled_window(current, original).loc[:, ["row_id", "y"]].copy()
    i, j = labels.index[labels["y"].eq(0)][0], labels.index[labels["y"].eq(1)][0]
    labels.loc[i, "y"], labels.loc[j, "y"] = 1, 0
    content = csv_bytes(labels)
    path.write_bytes(content)
    forged = Trigger(
        trigger.manifest,
        replace(current, files={"current_labels.csv": sha256(content)}),
        trigger.decision,
        "now",
    )
    with pytest.raises(IntegrityError, match="differ from New Data Pool"):
        load_training_data(tmp_path, "contact_drift", forged)
