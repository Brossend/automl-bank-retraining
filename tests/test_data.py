import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from zipfile import ZipFile

import pandas as pd
import pytest
from conftest import make_csv

from src.config import (
    ARCHIVE_NAME,
    CSV_NAME,
    FIGURES_DIR,
    HOLDOUT_DIR,
    PROCESSED_DIR,
    DatasetSource,
)
from src.data import assign_windows, load_development_window, prepare_records, verify_windows
from src.download_data import DatasetError, ensure_dataset, sha256
from src.integrity import MANIFEST_PATH, read_manifest
from src.prepare_data import prepare_dataset
from src.schema import FEATURE_COLUMNS, read_raw_csv


def zip_bytes(name: str, content: bytes) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(name, content)
    return buffer.getvalue()


@pytest.fixture
def source_bundle(raw_csv: bytes) -> tuple[DatasetSource, bytes]:
    archive = zip_bytes("bank.zip", zip_bytes("bank-full.csv", raw_csv))
    return DatasetSource(
        "https://example.invalid/bank.zip", sha256(archive), sha256(raw_csv)
    ), archive


def block_network(url: str, *, timeout: int) -> None:
    pytest.fail(f"Unexpected network access to {url} with timeout {timeout}")


def test_verified_download_and_offline_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_bundle: tuple[DatasetSource, bytes],
    raw_csv: bytes,
) -> None:
    source, archive = source_bundle

    def open_fixture(url: str, *, timeout: int) -> BytesIO:
        assert url == source.url and timeout > 0
        return BytesIO(archive)

    monkeypatch.setattr("src.download_data.urlopen", open_fixture)
    path = ensure_dataset(tmp_path, source=source)
    assert path.read_bytes() == raw_csv
    assert (tmp_path / ARCHIVE_NAME).read_bytes() == archive
    assert sorted(file.name for file in tmp_path.iterdir()) == sorted([ARCHIVE_NAME, CSV_NAME])
    monkeypatch.setattr("src.download_data.urlopen", block_network)
    assert ensure_dataset(tmp_path, offline=True, source=source) == path
    assert ensure_dataset(tmp_path, source=source) == path
    path.unlink()
    assert ensure_dataset(tmp_path, offline=True, source=source).read_bytes() == raw_csv


def test_offline_without_cache_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.download_data.urlopen", block_network)
    with pytest.raises(DatasetError, match="Offline mode requires"):
        ensure_dataset(tmp_path, offline=True)


def test_network_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failed_download(url: str, *, timeout: int) -> BytesIO:
        raise URLError("fixture connection failure")

    monkeypatch.setattr("src.download_data.urlopen", failed_download)
    with pytest.raises(DatasetError, match="Could not download"):
        ensure_dataset(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("content", [b"bad zip", zip_bytes("bank.zip", b"bad nested zip")])
def test_rejects_malformed_archive(tmp_path: Path, content: bytes) -> None:
    source = DatasetSource("https://example.invalid", sha256(content), "0" * 64)
    (tmp_path / ARCHIVE_NAME).write_bytes(content)
    with pytest.raises(DatasetError, match="Invalid Bank Marketing archive"):
        ensure_dataset(tmp_path, offline=True, source=source)
    assert not (tmp_path / CSV_NAME).exists()


@pytest.mark.parametrize("file", [ARCHIVE_NAME, CSV_NAME])
def test_rejects_checksum_mismatch_without_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_bundle: tuple[DatasetSource, bytes],
    raw_csv: bytes,
    file: str,
) -> None:
    source, archive = source_bundle
    (tmp_path / ARCHIVE_NAME).write_bytes(archive)
    (tmp_path / CSV_NAME).write_bytes(raw_csv)
    damaged = tmp_path / file
    damaged.write_bytes(b"changed")
    monkeypatch.setattr("src.download_data.urlopen", block_network)
    with pytest.raises(DatasetError, match=f"SHA-256 mismatch for {file}"):
        ensure_dataset(tmp_path, source=source)
    assert damaged.read_bytes() == b"changed"


def test_rejects_unexpected_csv_inside_valid_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_bundle: tuple[DatasetSource, bytes]
) -> None:
    source, archive = source_bundle
    monkeypatch.setattr("src.download_data.urlopen", lambda *args, **kwargs: BytesIO(archive))
    with pytest.raises(DatasetError, match="SHA-256 mismatch for bank-full.csv"):
        ensure_dataset(tmp_path, source=replace(source, csv_sha256="0" * 64))
    assert not list(tmp_path.iterdir())


def test_stable_ids_and_separate_duplicate_policies(
    raw_csv: bytes, raw_rows: list[list[str]]
) -> None:
    version = sha256(raw_csv)
    records, profile = prepare_records(read_raw_csv(raw_csv), version)
    assert records["row_id"].is_unique
    assert records.loc[0, "row_id"] == f"{version}:1"
    assert profile.dropped_row_ids == [f"{version}:162"]
    assert profile.exact_duplicate_excess == 1
    assert profile.repeated_feature_groups == profile.repeated_feature_excess == 1
    assert profile.conflicting_label_groups == 1
    assert records.loc[0, "feature_group_id"] == records.loc[160, "feature_group_id"]
    assert records.loc[0, "y"] != records.loc[160, "y"]
    variant = make_csv(raw_rows, newline="\r\n")
    same_values, _ = prepare_records(read_raw_csv(variant), version)
    pd.testing.assert_frame_equal(same_values, records)
    other_version, _ = prepare_records(read_raw_csv(raw_csv), "0" * 64)
    assert records.loc[0, "row_id"] != other_version.loc[0, "row_id"]
    assert records["feature_group_id"].equals(other_version["feature_group_id"])


def test_split_is_reproducible_disjoint_and_preserves_source(raw_csv: bytes) -> None:
    raw = read_raw_csv(raw_csv)
    records, _ = prepare_records(raw, sha256(raw_csv))
    windows = assign_windows(records)
    repeated = assign_windows(records)
    assert all(verify_windows(records, windows).values())
    for name, frame in windows.items():
        pd.testing.assert_frame_equal(frame, repeated[name])
    key = records.loc[0, "feature_group_id"]
    assert sum(key in set(frame["feature_group_id"]) for frame in windows.values()) == 1
    expected = raw.drop_duplicates().reset_index(drop=True)
    pd.testing.assert_frame_equal(
        records.loc[:, list(FEATURE_COLUMNS)], expected[list(FEATURE_COLUMNS)]
    )
    assert records["y"].tolist() == expected["y"].map({"no": 0, "yes": 1}).tolist()


def test_manifest_and_holdout_isolation(
    tmp_path: Path, source_bundle: tuple[DatasetSource, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, archive = source_bundle
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / ARCHIVE_NAME).write_bytes(archive)
    monkeypatch.setattr("src.download_data.urlopen", block_network)
    counts = prepare_dataset(tmp_path, cache, offline=True, source=source)
    manifest = json.loads((tmp_path / MANIFEST_PATH).read_text(encoding="utf-8"))
    assert manifest["source"]["archive_sha256"] == source.archive_sha256
    assert manifest["source"]["csv_sha256"] == source.csv_sha256
    assert manifest["split"]["n_splits"] == 20
    assert manifest["split"]["seed"] == 42
    assert manifest["windows"] == counts
    assert all(manifest["checks"].values())
    assert sum(window["rows"] for window in counts.values()) == 161
    assert len(manifest["files"]) == 14
    assert len(list((tmp_path / FIGURES_DIR).glob("*.png"))) == 5
    for path, expected in manifest["files"].items():
        content = (tmp_path / path).read_bytes()
        assert sha256(content) == expected["sha256"]
        assert len(content) == expected["bytes"]

    features = pd.read_csv(tmp_path / HOLDOUT_DIR / "ab_test_features.csv")
    labels = pd.read_csv(tmp_path / HOLDOUT_DIR / "ab_test_labels.csv")
    assert list(features.columns) == ["row_id", "feature_group_id", *FEATURE_COLUMNS]
    assert list(labels.columns) == ["row_id", "y"]
    assert features["row_id"].equals(labels["row_id"])
    train = load_development_window(
        tmp_path, "historical_train", manifest=read_manifest(tmp_path, source=source)
    )
    assert not set(train["row_id"]) & set(features["row_id"])
    assert not (tmp_path / PROCESSED_DIR / "ab_test.csv").exists()
    for holdout in ("ab_test", "ab_test_features", "../holdout"):
        with pytest.raises(ValueError, match="Not a development window"):
            load_development_window(tmp_path, holdout)
