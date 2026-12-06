"""Проверка фактических меток и подготовка данных кандидата B."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DIR
from src.data import load_development_window, window_counts
from src.download_data import sha256
from src.drift_config import DRIFT_DATA
from src.drift_scenarios import POOL_CSV, CurrentWindow, check_disjoint
from src.integrity import IntegrityError, fingerprint
from src.retraining_trigger import Trigger
from src.schema import DEVELOPMENT_COLUMNS, read_csv_frame

STRATEGY = "historical_train_then_verified_labelled_current"
FINGERPRINT_FIELDS = (
    "strategy",
    "data_fingerprint",
    "current_window_fingerprint",
    "historical_sha256",
    "new_data_pool_sha256",
    "current_sha256",
    "ordered_rows_fingerprint",
    "historical",
    "current",
    "combined",
    "disjoint_by_row_and_group",
)


@dataclass(frozen=True)
class TrainingData:
    frame: pd.DataFrame
    training_fingerprint: str
    document: dict[str, object]


def join_labelled_window(window: CurrentWindow, content: bytes) -> pd.DataFrame:
    if window.files is None or window.identifiers is None:
        raise IntegrityError("Current window lacks verified source identifiers or checksums")
    if sha256(content) != window.files["current_labels.csv"]:
        raise IntegrityError("Current labels CSV SHA-256 mismatch")
    labels = read_csv_frame(content, ("row_id", "y"), ",")
    if not labels["row_id"].is_unique:
        raise IntegrityError("Current window contains duplicate labels")
    if set(labels["row_id"]) != set(window.identifiers["row_id"]):
        raise IntegrityError("Current labels and features have different row_id sets")
    if not labels["y"].isin(("0", "1")).all():
        raise IntegrityError("Current labels must be encoded as 0 or 1")
    if not window.identifiers.index.equals(window.features.index):
        raise IntegrityError("Current row identifiers and features are not aligned")
    labels["y"] = labels["y"].astype("int64")
    current = pd.concat([window.identifiers, window.features], axis=1)
    joined: pd.DataFrame = current.merge(labels, on="row_id", validate="one_to_one", sort=False)
    if window_counts(joined) != window.diagnostics:
        raise IntegrityError("Current labels disagree with the scenario manifest")
    return joined


def verify_origin(joined: pd.DataFrame, pool: pd.DataFrame) -> None:
    expected = pool.loc[pool["feature_group_id"].isin(joined["feature_group_id"])]
    try:
        pd.testing.assert_frame_equal(
            joined.set_index("row_id").sort_index(), expected.set_index("row_id").sort_index()
        )
    except AssertionError as exc:
        raise IntegrityError(
            "Current rows, groups, features or labels differ from New Data Pool"
        ) from exc


def load_training_data(root: Path, scenario: str, trigger: Trigger) -> TrainingData:
    label_path = root / DRIFT_DATA / scenario / "current_labels.csv"
    try:
        content = label_path.read_bytes()
    except FileNotFoundError as exc:
        raise IntegrityError(
            "Current labels are unavailable; candidate training was not started"
        ) from exc
    joined = join_labelled_window(trigger.current, content)
    manifest = trigger.manifest
    pool = load_development_window(root, "new_data_pool", manifest=manifest)
    verify_origin(joined, pool)
    historical = load_development_window(root, "historical_train", manifest=manifest)
    check_disjoint(historical, joined)
    combined = pd.concat([historical, joined], ignore_index=True).loc[:, list(DEVELOPMENT_COLUMNS)]
    body = {
        "strategy": STRATEGY,
        "data_fingerprint": manifest.fingerprint,
        "current_window_fingerprint": trigger.current.fingerprint,
        "historical_sha256": manifest.files[(PROCESSED_DIR / "historical_train.csv").as_posix()],
        "new_data_pool_sha256": manifest.files[POOL_CSV],
        "current_sha256": trigger.current.files,
        "ordered_rows_fingerprint": fingerprint(combined["row_id"].tolist()),
        "historical": window_counts(historical),
        "current": window_counts(joined),
        "combined": window_counts(combined),
        "disjoint_by_row_and_group": True,
    }
    digest = fingerprint(body)
    return TrainingData(combined, digest, {**body, "training_fingerprint": digest})
