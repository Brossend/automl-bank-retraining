"""Небольшая локальная фикстура со схемой исходного CSV."""

import csv
from io import StringIO

import pytest

from src.schema import RAW_COLUMNS


@pytest.fixture
def raw_rows() -> list[list[str]]:
    rows = [
        [
            "35",
            "management",
            "single",
            "unknown",
            "no",
            str(index - 100),
            "yes",
            "no",
            "unknown",
            "5",
            "may",
            "120",
            "1",
            "-1",
            "0",
            "unknown",
            "yes" if index % 2 else "no",
        ]
        for index in range(160)
    ]
    repeated = rows[0].copy()
    repeated[11] = "121"
    repeated[-1] = "yes"
    return [*rows, repeated, rows[0].copy()]


def make_csv(
    rows: list[list[str]], columns: tuple[str, ...] = RAW_COLUMNS, newline: str = "\n"
) -> bytes:
    buffer = StringIO()
    writer = csv.writer(buffer, delimiter=";", lineterminator=newline)
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


@pytest.fixture
def raw_csv(raw_rows: list[list[str]]) -> bytes:
    return make_csv(raw_rows)
