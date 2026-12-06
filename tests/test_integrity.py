import json
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

from src.baseline import load_baseline_data
from src.config import ARCHIVE_NAME, PROCESSED_DIR, DatasetSource
from src.data import load_development_window
from src.download_data import sha256
from src.integrity import MANIFEST_PATH, IntegrityError, read_manifest
from src.prepare_data import json_bytes, prepare_dataset

TRAIN = PROCESSED_DIR / "historical_train.csv"


@pytest.fixture
def prepared(tmp_path: Path, raw_csv: bytes, monkeypatch: pytest.MonkeyPatch) -> DatasetSource:
    raw = BytesIO()
    with ZipFile(raw, "w") as inner:
        inner.writestr("bank-full.csv", raw_csv)
    archive = BytesIO()
    with ZipFile(archive, "w") as outer:
        outer.writestr("bank.zip", raw.getvalue())
    source = DatasetSource("https://example.invalid", sha256(archive.getvalue()), sha256(raw_csv))
    (tmp_path / ARCHIVE_NAME).write_bytes(archive.getvalue())
    monkeypatch.setattr("src.prepare_data.data_figures", lambda *_: {})
    prepare_dataset(tmp_path, tmp_path, offline=True, source=source)
    return source


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("csv", "SHA-256 mismatch"),
        ("json", "Invalid prepared data manifest"),
        ("schema", "schema version"),
        ("schema_file", "schema.json"),
        ("source", "source dataset version"),
        ("counts", "class distribution"),
        ("groups", "feature_group_id"),
        ("types", "range in day"),
        ("row_ids", "duplicate row_id"),
    ],
)
def test_detects_tampering(
    tmp_path: Path, prepared: DatasetSource, change: str, error: str
) -> None:
    manifest_path = tmp_path / MANIFEST_PATH
    manifest = json.loads(manifest_path.read_bytes())
    csv_path = tmp_path / TRAIN
    if change == "json":
        manifest_path.write_bytes(b"{")
    elif change == "schema":
        manifest["schema_version"] = "0.0.0"
    elif change == "schema_file":
        (tmp_path / PROCESSED_DIR / "schema.json").write_bytes(b"{}")
    elif change == "source":
        manifest["source"]["archive_sha256"] = "0" * 64
    elif change == "counts":
        manifest["windows"]["historical_train"]["yes"] += 1
        manifest["windows"]["historical_train"]["no"] -= 1
    else:
        header, *rows = csv_path.read_text(encoding="utf-8").splitlines()
        fields = rows[0].split(",")
        if change == "groups":
            fields[1] = "0" * 64
        elif change == "types":
            fields[header.split(",").index("day")] = "99"
        elif change == "row_ids":
            fields[0] = rows[1].split(",")[0]
        else:
            fields[1] = "different"
        csv_path.write_bytes(("\n".join([header, ",".join(fields), *rows[1:]]) + "\n").encode())
        if change != "csv":
            manifest["files"][TRAIN.as_posix()]["sha256"] = sha256(csv_path.read_bytes())
    if change != "json":
        manifest_path.write_bytes(json_bytes(manifest))
    with pytest.raises(IntegrityError, match=error):
        load_development_window(
            tmp_path, "historical_train", manifest=read_manifest(tmp_path, source=prepared)
        )


def test_fingerprint_stability_and_no_holdout_reads(
    tmp_path: Path, prepared: DatasetSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = read_manifest(tmp_path, source=prepared)
    path = tmp_path / MANIFEST_PATH
    raw = json.loads(path.read_bytes())
    raw["files"]["reports/figures/data/plot.png"] = {"sha256": "different"}
    raw["generated_at"] = "another timestamp"
    path.write_text(json.dumps(raw, sort_keys=True), encoding="utf-8")
    assert first.fingerprint == read_manifest(tmp_path, source=prepared).fingerprint
    raw["files"]["data/holdout/bank-marketing/ab_test_features.csv"]["sha256"] = "1" * 64
    path.write_bytes(json_bytes(raw))
    assert first.fingerprint != read_manifest(tmp_path, source=prepared).fingerprint
    monkeypatch.setattr(
        "src.baseline.read_manifest", lambda root: read_manifest(root, source=prepared)
    )
    monkeypatch.setattr(
        "src.baseline.EXPECTED_WINDOWS",
        {name: first.counts[name] for name in ("historical_train", "validation")},
    )
    read_bytes = Path.read_bytes

    def scoped_read(file: Path, *args: Any, **kwargs: Any) -> bytes:
        assert not {"holdout", "raw", "figures"} & set(file.parts)
        assert file.name not in ("reference.csv", "new_data_pool.csv", ARCHIVE_NAME)
        return read_bytes(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", scoped_read)
    data = load_baseline_data(tmp_path)
    assert len(data.train) == first.counts["historical_train"]["rows"]
