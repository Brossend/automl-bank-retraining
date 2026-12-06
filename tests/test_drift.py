import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.download_data import write_atomic
from src.drift import (
    Buckets,
    compare_feature,
    numeric_buckets,
    retraining_required,
    smoothed_shares,
)
from src.drift_config import DRIFT_REPORTS
from src.integrity import IntegrityError
from src.monitor_drift import main
from src.schema import CATEGORIES


def test_psi_expected_value_and_symmetry() -> None:
    buckets = Buckets("categorical", ("a", "b"))
    forward = compare_feature("x", buckets, [50, 50], [75, 25], 1e-6, 0.2)
    reverse = compare_feature("x", buckets, [75, 25], [50, 50], 1e-6, 0.2)
    assert forward.psi == pytest.approx(0.25 * math.log(3))
    assert forward.psi == pytest.approx(reverse.psi)
    assert forward.exceeds_threshold
    same = compare_feature("x", buckets, [2, 8], [40, 160], 1e-6, 0.2)
    assert same.psi == 0


def test_psi_empty_buckets_and_normalization() -> None:
    buckets = Buckets("categorical", ("a", "b", "c"))
    result = compare_feature("x", buckets, [0, 20, 0], [30, 0, 0], 1e-6, 0.2)
    assert math.isfinite(result.psi)
    for bucket in result.buckets:
        assert math.isfinite(bucket.contribution)
        assert bucket.reference_smoothed > 0 and bucket.current_smoothed > 0
    assert smoothed_shares([0, 30, 0], 1e-6) == pytest.approx(
        [1e-6 / 1.000002, 1 / 1.000002, 1e-6 / 1.000002]
    )
    assert sum(bucket.reference_smoothed for bucket in result.buckets) == pytest.approx(1)
    with pytest.raises(ValueError, match="Invalid PSI counts"):
        smoothed_shares([0, 0], 1e-6)


def test_numeric_tied_quantiles_and_open_tails() -> None:
    reference = pd.Series([-20] * 12 + [0] * 12 + [20] * 12)
    buckets = numeric_buckets(reference, 10)
    assert 0 < len(buckets.cuts) < 9 and len(buckets.cuts) == len(set(buckets.cuts))
    assert sum(buckets.counts(reference)) == len(reference)
    current = pd.Series([-10_000, -20, 0, 20, 20_000])
    counts = buckets.counts(current)
    assert sum(counts) == 5 and counts[0] >= 1 and counts[-1] >= 1


def test_numeric_constant_and_pdays_special_bucket() -> None:
    constant = numeric_buckets(pd.Series([5] * 10), 10)
    assert constant.labels == ("<5", "=5", ">5")
    assert constant.counts(pd.Series([-5, 5, 8])) == [1, 1, 1]
    only_sentinel = numeric_buckets(pd.Series([-1] * 10), 10, -1)
    assert only_sentinel.counts(pd.Series([-1, 0, 150])) == [1, 2]
    mixed = numeric_buckets(pd.Series([-1, -1, 0, 2, 3, 4]), 10, -1)
    assert mixed.cuts == numeric_buckets(pd.Series([0, 2, 3, 4]), 10).cuts
    assert mixed.counts(pd.Series([-1, 17]))[0] == 1


def test_categorical_unknown_absent_allowed_and_invalid_category() -> None:
    buckets = Buckets("categorical", CATEGORIES["contact"])
    reference = buckets.counts(pd.Series(["cellular", "unknown"], name="contact"))
    current = buckets.counts(pd.Series(["cellular", "telephone"], name="contact"))
    assert reference == [1, 0, 1] and current == [1, 1, 0]
    result = compare_feature("contact", buckets, reference, current, 1e-6, 0.2)
    assert result.buckets[1].reference_share == 0
    assert result.buckets[1].reference_smoothed > 0
    with pytest.raises(ValueError, match="Invalid category"):
        buckets.counts(pd.Series(["invalid"]))
    with pytest.raises(ValueError, match="without missing"):
        buckets.counts(pd.Series([None]))


def test_threshold_is_strict() -> None:
    assert not retraining_required([0.0, 0.2], 0.2)
    assert retraining_required([math.nextafter(0.2, 1)], 0.2)


def test_atomic_write_preserves_old_file_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "decision.json"
    write_atomic(path, b'{"old":true}')

    def fail(*_: object) -> None:
        raise OSError("cannot replace")

    monkeypatch.setattr("src.download_data.os.replace", fail)
    with pytest.raises(OSError, match="cannot replace"):
        write_atomic(path, b'{"new":true}')
    assert path.read_bytes() == b'{"old":true}'
    assert list(tmp_path.iterdir()) == [path]


def test_failed_run_replaces_previous_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decision = tmp_path / DRIFT_REPORTS / "no_drift" / "decision.json"
    write_atomic(decision, b'{"check_id":"old","status":"ok_no_drift","retraining_required":false}')

    def fail(*_: object) -> None:
        pending = json.loads(decision.read_bytes())
        assert pending["status"] == "running" and pending["check_id"] == "new"
        raise IntegrityError("corrupted input")

    monkeypatch.setattr("src.monitor_drift.run_commands", fail)
    with pytest.raises(SystemExit) as exc:
        main(["--root", str(tmp_path), "--check-id", "new", "--local-only", "check", "no_drift"])
    assert exc.value.code == 1
    result = json.loads(decision.read_bytes())
    assert result["status"] == "error" and result["check_id"] == "new"
    assert result["retraining_required"] is None
    assert result["reason"] == "corrupted input"
