import pytest
from conftest import make_csv

from src.data import prepare_records
from src.download_data import sha256
from src.schema import FEATURE_COLUMNS, RAW_COLUMNS, SchemaError, read_raw_csv


@pytest.mark.parametrize("columns", [RAW_COLUMNS[:-1], (*RAW_COLUMNS, "extra"), RAW_COLUMNS[::-1]])
def test_rejects_missing_extra_or_reordered_headers(
    raw_rows: list[list[str]], columns: tuple[str, ...]
) -> None:
    with pytest.raises(SchemaError, match="header"):
        read_raw_csv(make_csv(raw_rows, columns=columns))


def test_rejects_malformed_record(raw_rows: list[list[str]]) -> None:
    raw_rows[0].append("extra")
    with pytest.raises(SchemaError, match="field count"):
        read_raw_csv(make_csv(raw_rows))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("age", "no", "integers in age"),
        ("age", "12", "range in age"),
        ("balance", "1.5", "integers in balance"),
        ("balance", str(2**64), "int64 range in balance"),
        ("day", "32", "range in day"),
        ("campaign", "0", "range in campaign"),
        ("pdays", "-2", "range in pdays"),
        ("previous", "-1", "range in previous"),
        ("duration", "-1", "range in duration"),
        ("job", "invented", "Invalid values in job"),
        ("loan", "unknown", "Invalid values in loan"),
        ("y", "maybe", "Invalid values in y"),
        ("contact", "", "Missing data"),
    ],
)
def test_rejects_invalid_values(
    raw_rows: list[list[str]], column: str, value: str, message: str
) -> None:
    raw_rows[0][RAW_COLUMNS.index(column)] = value
    with pytest.raises(SchemaError, match=message):
        read_raw_csv(make_csv(raw_rows))


def test_projection_and_sentinels(raw_csv: bytes) -> None:
    raw = read_raw_csv(raw_csv)
    frame, _ = prepare_records(raw, sha256(raw_csv))
    assert list(frame.columns) == ["row_id", "feature_group_id", *FEATURE_COLUMNS, "y"]
    assert "duration" not in frame
    assert len(FEATURE_COLUMNS) == 15
    assert not {"duration", "y", "row_id", "feature_group_id"}.intersection(FEATURE_COLUMNS)
    assert frame["y"].head(2).tolist() == [0, 1]
    assert int(frame.loc[0, "balance"]) == -100
    assert int(frame.loc[0, "pdays"]) == -1
    assert frame.loc[0, "contact"] == "unknown"
    assert not frame.isna().any().any()
