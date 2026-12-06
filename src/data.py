"""Подготовка записей, групповое разбиение и доступ к окнам разработки."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import DEVELOPMENT_WINDOWS, PROCESSED_DIR, SPLIT_SEED, WINDOW_FOLDS
from src.schema import (
    CATEGORIES,
    DEVELOPMENT_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMNS,
    LABELS,
    NUMERIC_RANGES,
    feature_group_ids,
)


@dataclass(frozen=True)
class DataProfile:
    source_rows: int
    exact_duplicate_excess: int
    dropped_row_ids: list[str]
    feature_group_count: int
    repeated_feature_groups: int
    repeated_feature_excess: int
    conflicting_label_groups: int
    pdays_minus_one: int


def row_id(csv_sha256: str, source_record: int) -> str:
    return f"{csv_sha256}:{source_record}"


def prepare_records(raw: pd.DataFrame, csv_sha256: str) -> tuple[pd.DataFrame, DataProfile]:
    """Назначить ID до дедупликации, сохраняя номера исходных записей."""
    ids = pd.Series(
        [row_id(csv_sha256, number) for number in range(1, len(raw) + 1)],
        index=raw.index,
        dtype="string",
    )
    duplicates = raw.duplicated(keep="first")
    source = raw.loc[~duplicates]
    features = source.loc[:, list(FEATURE_COLUMNS)]
    records = features.copy()
    records["row_id"] = ids.loc[source.index]
    records["feature_group_id"] = feature_group_ids(features)
    records["y"] = source["y"].map(LABELS).astype("int64")
    records = records.loc[:, list(DEVELOPMENT_COLUMNS)].reset_index(drop=True)
    groups = records.groupby("feature_group_id", sort=False)["y"]
    sizes = groups.size()
    if not records["row_id"].is_unique or len(sizes) != len(features.drop_duplicates()):
        raise ValueError("Inconsistent row or feature group IDs")
    profile = DataProfile(
        source_rows=len(raw),
        exact_duplicate_excess=int(duplicates.sum()),
        dropped_row_ids=ids.loc[duplicates].tolist(),
        feature_group_count=len(sizes),
        repeated_feature_groups=int(sizes.gt(1).sum()),
        repeated_feature_excess=len(records) - len(sizes),
        conflicting_label_groups=int(groups.nunique().gt(1).sum()),
        pdays_minus_one=int(records["pdays"].eq(-1).sum()),
    )
    return records, profile


def assign_windows(records: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Объединить тестовые части соседних CV-фолдов в непересекающиеся окна."""
    groups, _ = pd.factorize(records["feature_group_id"], sort=False)
    splitter = StratifiedGroupKFold(
        n_splits=sum(WINDOW_FOLDS.values()), shuffle=True, random_state=SPLIT_SEED
    )
    folds = iter(splitter.split(records.loc[:, list(FEATURE_COLUMNS)], records["y"], groups))
    windows = {}
    for name, fold_count in WINDOW_FOLDS.items():
        positions = sorted(int(row) for _ in range(fold_count) for row in next(folds)[1])
        windows[name] = records.iloc[positions]
    return windows


def verify_windows(records: pd.DataFrame, windows: dict[str, pd.DataFrame]) -> dict[str, bool]:
    seen_ids: set[str] = set()
    seen_groups: set[str] = set()
    if tuple(windows) != tuple(WINDOW_FOLDS):
        raise ValueError("Unexpected dataset windows")
    for name, window in windows.items():
        ids = set(window["row_id"])
        groups = set(window["feature_group_id"])
        if len(ids) != len(window) or seen_ids & ids or seen_groups & groups:
            raise ValueError(f"ID or feature group overlap at {name}")
        if set(window["y"]) != set(LABELS.values()):
            raise ValueError(f"Both classes required in {name}")
        seen_ids.update(ids)
        seen_groups.update(groups)
    if seen_ids != set(records["row_id"]):
        raise ValueError("Window rows do not cover the prepared dataset")
    combined = pd.concat(windows.values()).sort_index()
    pd.testing.assert_frame_equal(combined, records)
    return {
        "all_prepared_rows_covered": True,
        "row_ids_disjoint": True,
        "feature_group_ids_disjoint": True,
        "feature_values_preserved": True,
        "target_labels_preserved": True,
        "both_classes_in_each_window": True,
    }


def window_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "rows": len(frame),
        "no": int(frame["y"].eq(0).sum()),
        "yes": int(frame["y"].eq(1).sum()),
    }


def load_development_window(project_root: Path, window: str) -> pd.DataFrame:
    """Загрузить только один из четырёх явно разрешённых наборов для разработки."""
    if window not in DEVELOPMENT_WINDOWS:
        raise ValueError(f"Not a development window: {window}")
    dtypes = {
        **dict.fromkeys(NUMERIC_RANGES, "int64"),
        **dict.fromkeys((*CATEGORIES, *ID_COLUMNS), "string"),
        "y": "int64",
    }
    frame = pd.read_csv(
        project_root / PROCESSED_DIR / f"{window}.csv", dtype=dtypes, keep_default_na=False
    )
    if tuple(frame.columns) != DEVELOPMENT_COLUMNS:
        raise ValueError(f"Unexpected columns in development window: {window}")
    return frame
