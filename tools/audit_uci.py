"""Профиль исходного архива UCI. Скрипт выводит статистику без записи выборок."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

WINDOW_FOLDS = {
    "historical_train": 8,
    "reference": 2,
    "new_data_pool": 5,
    "validation": 2,
    "ab_test": 3,
}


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


def audit_window_sizes(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    features = frame.drop(columns=["duration", "y"])
    keys = pd.MultiIndex.from_frame(features)
    groups, _ = pd.factorize(keys, sort=False)
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
    fold_rows = iter(test_rows for _, test_rows in folds.split(features, frame["y"], groups))
    windows = {}
    used_rows: set[int] = set()
    used_groups: set[int] = set()
    for name, fold_count in WINDOW_FOLDS.items():
        rows = [int(row) for _ in range(fold_count) for row in next(fold_rows)]
        window_groups = {int(groups[row]) for row in rows}
        if used_rows.intersection(rows) or used_groups.intersection(window_groups):
            raise ValueError(f"Windows overlap: {name}")
        used_rows.update(rows)
        used_groups.update(window_groups)
        labels = frame.iloc[rows]["y"]
        windows[name] = {
            "rows": len(rows),
            "no": int(labels.eq("no").sum()),
            "yes": int(labels.eq("yes").sum()),
        }
    if len(used_rows) != len(frame):
        raise ValueError("Window coverage differs from the number of source rows")
    return windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive.read_bytes()
    with ZipFile(BytesIO(archive)) as outer:
        nested = outer.read("bank.zip")
    with ZipFile(BytesIO(nested)) as inner:
        csvs = {name: inner.read(name) for name in ("bank.csv", "bank-full.csv")}
    frames = {name: pd.read_csv(BytesIO(data), sep=";") for name, data in csvs.items()}
    small, full = frames["bank.csv"], frames["bank-full.csv"]
    if list(small.columns) != list(full.columns):
        raise ValueError("The two input files must share the same schema")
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
        "windows_check": audit_window_sizes(full.drop_duplicates().reset_index(drop=True)),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
