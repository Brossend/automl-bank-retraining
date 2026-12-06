"""Профиль исходного архива UCI. Скрипт выводит статистику без записи выборок."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from src.data import assign_windows, prepare_records, verify_windows, window_counts
from src.download_data import read_bank_member
from src.schema import read_raw_csv


def profile(frame: pd.DataFrame) -> dict[str, Any]:
    features = frame.drop(columns=["duration", "y"])
    feature_label_pairs = frame.drop(columns=["duration"]).drop_duplicates()
    return {
        "rows": len(frame),
        "types": frame.dtypes.astype(str).to_dict(),
        "labels": frame["y"].value_counts().to_dict(),
        "null_by_column": frame.isna().sum().to_dict(),
        "empty_by_column": frame.eq("").sum().to_dict(),
        "unknown_by_column": frame.eq("unknown").sum().to_dict(),
        "pdays_minus_one": int(frame["pdays"].eq(-1).sum()),
        "exact_duplicate_excess": int(frame.duplicated().sum()),
        "feature_label_duplicate_excess": len(frame) - len(feature_label_pairs),
        "feature_duplicate_excess": int(features.duplicated().sum()),
        "feature_keys_with_conflicting_labels": int(
            feature_label_pairs.duplicated(subset=list(features.columns)).sum()
        ),
    }


def row_keys(frame: pd.DataFrame) -> set[tuple[object, ...]]:
    return set(frame.itertuples(index=False, name=None))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive.read_bytes()
    csvs = {name: read_bank_member(archive, name) for name in ("bank.csv", "bank-full.csv")}
    frames = {name: pd.read_csv(BytesIO(data), sep=";") for name, data in csvs.items()}
    small, full = frames["bank.csv"], frames["bank-full.csv"]
    if list(small.columns) != list(full.columns):
        raise ValueError("The two input files must share the same schema")
    records, _ = prepare_records(
        read_raw_csv(csvs["bank-full.csv"]), hashlib.sha256(csvs["bank-full.csv"]).hexdigest()
    )
    windows = assign_windows(records)
    verify_windows(records, windows)
    report = {
        "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "csv_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in csvs.items()},
        "profiles": {name: profile(frame) for name, frame in frames.items()},
        "overlap": {
            "full_rows": len(row_keys(small) & row_keys(full)),
            "features_without_duration_or_y": len(
                row_keys(small.drop(columns=["duration", "y"]))
                & row_keys(full.drop(columns=["duration", "y"]))
            ),
        },
        "windows_check": {name: window_counts(frame) for name, frame in windows.items()},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
