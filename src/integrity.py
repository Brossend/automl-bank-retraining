"""Проверка манифеста и конкретных наборов без чтения holdout."""

import json
import re
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from src.config import (
    ARCHIVE_NAME,
    CSV_NAME,
    DEVELOPMENT_WINDOWS,
    HOLDOUT_DIR,
    PROCESSED_DIR,
    SCHEMA_VERSION,
    SPLIT_SEED,
    UCI_SOURCE,
    WINDOW_FOLDS,
    DatasetSource,
)
from src.download_data import sha256
from src.schema import schema_document

MANIFEST_PATH = PROCESSED_DIR / "split_manifest.json"
DATA_PATHS = (
    *(PROCESSED_DIR / f"{name}.csv" for name in DEVELOPMENT_WINDOWS),
    PROCESSED_DIR / "window_assignments.csv",
    HOLDOUT_DIR / "ab_test_features.csv",
    HOLDOUT_DIR / "ab_test_labels.csv",
)
CHECKS = (
    "all_prepared_rows_covered",
    "all_source_rows_accounted_for",
    "row_ids_disjoint",
    "feature_group_ids_disjoint",
    "feature_values_preserved",
    "target_labels_preserved",
    "both_classes_in_each_window",
)


class IntegrityError(ValueError):
    """Артефакт данных расходится с утверждённым контрактом."""


@dataclass(frozen=True)
class DataManifest:
    root: Path
    fingerprint: str
    csv_sha256: str
    files: dict[str, str]
    counts: dict[str, dict[str, int]]


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint(value: object) -> str:
    return sha256(canonical_json(value).encode("utf-8"))


def read_manifest(root: Path, *, source: DatasetSource = UCI_SOURCE) -> DataManifest:
    try:
        manifest = json.loads((root / MANIFEST_PATH).read_bytes())
        if manifest["schema_version"] != SCHEMA_VERSION:
            raise IntegrityError("Unexpected manifest schema version")
        expected_source = {
            "archive_sha256": source.archive_sha256,
            "csv_sha256": source.csv_sha256,
            "url": source.url,
            "archive": ARCHIVE_NAME,
            "member": f"bank.zip/{CSV_NAME}",
        }
        if manifest["source"] != expected_source:
            raise IntegrityError("Unexpected source dataset version in manifest")
        expected_split = {
            "algorithm": "StratifiedGroupKFold",
            "scikit_learn": version("scikit-learn"),
            "seed": SPLIT_SEED,
            "shuffle": True,
            "n_splits": sum(WINDOW_FOLDS.values()),
            "folds_per_window": WINDOW_FOLDS,
            "groups": "feature_group_id factorized in first occurrence order",
        }
        if manifest["split"] != expected_split:
            raise IntegrityError("Unexpected split configuration in manifest")
        if any(manifest["checks"][name] is not True for name in CHECKS):
            raise IntegrityError("Manifest dataset integrity checks were not all successful")

        schema_path = PROCESSED_DIR / "schema.json"
        files = {}
        for path in (*DATA_PATHS, schema_path):
            name = path.as_posix()
            digest = manifest["files"][name]["sha256"]
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise IntegrityError(f"Invalid SHA-256 in manifest for {name}")
            files[name] = digest
        schema = (root / schema_path).read_bytes()
        if sha256(schema) != files[schema_path.as_posix()] or json.loads(schema) != json.loads(
            json.dumps(schema_document())
        ):
            raise IntegrityError("Prepared schema.json does not match the current schema")
        counts: dict[str, dict[str, int]] = {
            name: validate_counts(manifest["windows"][name], name) for name in WINDOW_FOLDS
        }
    except (KeyError, TypeError, OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise IntegrityError(f"Invalid prepared data manifest: {exc}") from exc

    dataset_version = fingerprint(
        {
            "source": expected_source,
            "schema_version": SCHEMA_VERSION,
            "split": expected_split,
            "files": files,
        }
    )
    return DataManifest(root.resolve(), dataset_version, source.csv_sha256, files, counts)


def validate_counts(counts: Any, window: str) -> dict[str, int]:
    if (
        not isinstance(counts, dict)
        or set(counts) != {"rows", "no", "yes"}
        or any(type(number) is not int or number <= 0 for number in counts.values())
        or counts["no"] + counts["yes"] != counts["rows"]
    ):
        raise IntegrityError(f"Invalid class counts for {window} in manifest")
    return {name: int(counts[name]) for name in ("rows", "no", "yes")}
