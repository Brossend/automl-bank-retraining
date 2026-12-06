"""Версии, пути и параметры воспроизводимой подготовки."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSource:
    url: str
    archive_sha256: str
    csv_sha256: str


UCI_SOURCE = DatasetSource(
    url="https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip",
    archive_sha256="e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
    csv_sha256="d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d",
)
ARCHIVE_NAME = "bank-marketing.zip"
CSV_NAME = "bank-full.csv"
DATASET = Path("bank-marketing")
RAW_DIR = Path("data/raw") / DATASET
PROCESSED_DIR = Path("data/processed") / DATASET
HOLDOUT_DIR = Path("data/holdout") / DATASET
FIGURES_DIR = Path("reports/figures/data")
REPORT_PATH = Path("reports/data_preparation_report.json")

SCHEMA_VERSION = "1.0.0"
SPLIT_SEED = 42
WINDOW_FOLDS = {
    "historical_train": 8,
    "reference": 2,
    "new_data_pool": 5,
    "validation": 2,
    "ab_test": 3,
}
DEVELOPMENT_WINDOWS = ("historical_train", "reference", "new_data_pool", "validation")
