"""Команда подготовки и записи проверенного набора Bank Marketing."""

import argparse
import json
import logging
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.config import (
    ARCHIVE_NAME,
    CSV_NAME,
    DEVELOPMENT_WINDOWS,
    HOLDOUT_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    REPORT_PATH,
    SCHEMA_VERSION,
    SPLIT_SEED,
    UCI_SOURCE,
    WINDOW_FOLDS,
    DatasetSource,
)
from src.data import assign_windows, prepare_records, verify_windows, window_counts
from src.data_figures import data_figures
from src.download_data import DatasetError, ensure_dataset, sha256, verify_checksum, write_atomic
from src.schema import FEATURE_COLUMNS, ID_COLUMNS, read_raw_csv, schema_document

LOGGER = logging.getLogger(__name__)
MANIFEST_PATH = PROCESSED_DIR / "split_manifest.json"


def json_bytes(document: object) -> bytes:
    return (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def csv_bytes(frame: pd.DataFrame) -> bytes:
    text: str = frame.to_csv(index=False, lineterminator="\n")
    return text.encode("utf-8")


def prepare_dataset(
    root: Path, cache_dir: Path, *, offline: bool = False, source: DatasetSource = UCI_SOURCE
) -> dict[str, dict[str, int]]:
    csv_path = ensure_dataset(cache_dir, offline=offline, source=source)
    csv_content = csv_path.read_bytes()
    verify_checksum(csv_content, source.csv_sha256, CSV_NAME)
    raw = read_raw_csv(csv_content)
    records, profile = prepare_records(raw, source.csv_sha256)
    windows = assign_windows(records)
    checks = verify_windows(records, windows)
    source_rows_accounted_for = len(records) + profile.exact_duplicate_excess == len(raw)
    if not source_rows_accounted_for:
        raise ValueError("Retained and exact duplicate records do not cover the source")
    checks["all_source_rows_accounted_for"] = True
    counts = {name: window_counts(window) for name, window in windows.items()}

    development = {name: windows[name] for name in DEVELOPMENT_WINDOWS}
    files = {PROCESSED_DIR / f"{name}.csv": csv_bytes(frame) for name, frame in development.items()}
    holdout = windows["ab_test"]
    files[HOLDOUT_DIR / "ab_test_features.csv"] = csv_bytes(
        holdout.loc[:, [*ID_COLUMNS, *FEATURE_COLUMNS]]
    )
    files[HOLDOUT_DIR / "ab_test_labels.csv"] = csv_bytes(holdout.loc[:, ["row_id", "y"]])
    assignments = pd.concat(
        [window.loc[:, list(ID_COLUMNS)].assign(window=name) for name, window in windows.items()]
    ).sort_index()
    files[PROCESSED_DIR / "window_assignments.csv"] = csv_bytes(assignments)
    files[PROCESSED_DIR / "schema.json"] = json_bytes(schema_document())
    files[REPORT_PATH] = json_bytes(
        {
            "source_profile": asdict(profile),
            "model_feature_count": len(FEATURE_COLUMNS),
            "prepared_dataset": window_counts(records),
            "windows": counts,
            "checks": checks,
        }
    )
    files.update(data_figures(counts, development))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            **asdict(source),
            "archive": ARCHIVE_NAME,
            "member": f"bank.zip/{CSV_NAME}",
        },
        "split": {
            "algorithm": "StratifiedGroupKFold",
            "scikit_learn": version("scikit-learn"),
            "seed": SPLIT_SEED,
            "shuffle": True,
            "n_splits": sum(WINDOW_FOLDS.values()),
            "folds_per_window": WINDOW_FOLDS,
            "groups": "feature_group_id factorized in first occurrence order",
        },
        "identifiers": {
            "row_id": "source CSV SHA-256 + ':' + one-based record number",
            "feature_group_id": "SHA-256 of the canonical UTF-8 JSON array of model features",
        },
        "windows": counts,
        "checks": checks,
        "files": {
            path.as_posix(): {"sha256": sha256(content), "bytes": len(content)}
            for path, content in files.items()
        },
    }
    for path, content in files.items():
        write_atomic(root / path, content)
    write_atomic(root / MANIFEST_PATH, json_bytes(manifest))
    LOGGER.info(
        "Prepared %s rows in %s windows; manifest at %s",
        len(records),
        len(windows),
        root / MANIFEST_PATH,
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Output project root")
    parser.add_argument("--cache-dir", type=Path, help="Override the local raw dataset directory")
    parser.add_argument("--offline", action="store_true", help="Require a verified local cache")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        prepare_dataset(args.root, args.cache_dir or args.root / RAW_DIR, offline=args.offline)
    except (DatasetError, OSError, ValueError) as exc:
        parser.exit(1, f"Data preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
