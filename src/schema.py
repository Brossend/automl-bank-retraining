"""Контракт Bank Marketing до контакта с клиентом."""

import csv
import hashlib
import json
from io import StringIO
from typing import Any

import pandas as pd

from src.config import SCHEMA_VERSION

RAW_COLUMNS = (
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "y",
)
FEATURE_COLUMNS = tuple(name for name in RAW_COLUMNS if name not in ("duration", "y"))
ID_COLUMNS = ("row_id", "feature_group_id")
LABELS = {"no": 0, "yes": 1}
NUMERIC_RANGES: dict[str, tuple[int | None, int | None]] = {
    "age": (18, 120),
    "balance": (None, None),
    "day": (1, 31),
    "campaign": (1, None),
    "pdays": (-1, None),
    "previous": (0, None),
}
CATEGORIES = {
    "job": (
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ),
    "marital": ("divorced", "married", "single"),
    "education": ("primary", "secondary", "tertiary", "unknown"),
    "default": ("no", "yes"),
    "housing": ("no", "yes"),
    "loan": ("no", "yes"),
    "contact": ("cellular", "telephone", "unknown"),
    "month": (
        "jan",
        "feb",
        "mar",
        "apr",
        "may",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    ),
    "poutcome": ("failure", "other", "success", "unknown"),
}
DEVELOPMENT_COLUMNS = (*ID_COLUMNS, *FEATURE_COLUMNS, "y")


class SchemaError(ValueError):
    """Данные нарушают утверждённый контракт."""


def read_raw_csv(content: bytes) -> pd.DataFrame:
    try:
        reader = csv.reader(
            StringIO(content.decode("utf-8"), newline=""), delimiter=";", strict=True
        )
        if tuple(next(reader, ())) != RAW_COLUMNS:
            raise SchemaError(
                "CSV header does not match the expected raw columns in canonical order"
            )
        rows = []
        for number, row in enumerate(reader, start=1):
            if len(row) != len(RAW_COLUMNS):
                raise SchemaError(f"Wrong field count in data record {number}")
            rows.append(row)
    except (UnicodeError, csv.Error) as exc:
        raise SchemaError("Invalid UTF-8 or CSV syntax") from exc
    return validate_raw(pd.DataFrame(rows, columns=list(RAW_COLUMNS), dtype="string"))


def validate_raw(frame: pd.DataFrame) -> pd.DataFrame:
    if tuple(frame.columns) != RAW_COLUMNS or frame.empty:
        raise SchemaError("Expected a non-empty dataset with the canonical raw columns")
    if frame.isna().any().any() or frame.eq("").any().any():
        raise SchemaError("Missing data in the source")
    typed = frame.copy()
    ranges = {**NUMERIC_RANGES, "duration": (0, None)}
    for name, (minimum, maximum) in ranges.items():
        text = frame[name].astype("string")
        if not text.str.fullmatch(r"(?:0|-?[1-9][0-9]*)").all():
            raise SchemaError(f"Expected canonical integers in {name}")
        try:
            values = text.astype("int64")
        except (ValueError, OverflowError) as exc:
            raise SchemaError(f"Integer out of int64 range in {name}") from exc
        if (minimum is not None and values.lt(minimum).any()) or (
            maximum is not None and values.gt(maximum).any()
        ):
            raise SchemaError(f"Value outside the allowed range in {name}")
        typed[name] = values

    for name, allowed in (*CATEGORIES.items(), ("y", tuple(LABELS))):
        if not frame[name].isin(allowed).all():
            invalid = frame.loc[~frame[name].isin(allowed), name].unique().tolist()
            raise SchemaError(f"Invalid values in {name}: {invalid[:5]}")
        typed[name] = frame[name].astype("string")
    if set(typed["y"]) != set(LABELS):
        raise SchemaError("Both target classes are required")
    return typed


def feature_group_ids(features: pd.DataFrame) -> pd.Series:
    if tuple(features.columns) != FEATURE_COLUMNS:
        raise SchemaError("Feature group keys require exactly the canonical model features")
    keys = (
        hashlib.sha256(
            json.dumps(row, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        for row in features.itertuples(index=False, name=None)
    )
    return pd.Series(keys, index=features.index, dtype="string", name="feature_group_id")


def schema_document() -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "scoring_time": "immediately_before_planned_phone_contact",
        "raw_columns": RAW_COLUMNS,
        "model_features": FEATURE_COLUMNS,
        "numeric": {
            name: {"dtype": "int64", "min": minimum, "max": maximum}
            for name, (minimum, maximum) in NUMERIC_RANGES.items()
        },
        "categorical": {
            name: {"dtype": "string", "values": values} for name, values in CATEGORIES.items()
        },
        "target": {"column": "y", "mapping": LABELS, "dtype": "int64"},
        "identifiers": ID_COLUMNS,
        "excluded_from_model": ("duration", "y", *ID_COLUMNS),
        "pdays_sentinel": {"value": -1, "meaning": "no_previous_contact"},
    }
