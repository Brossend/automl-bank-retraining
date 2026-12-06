import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.candidate import VALIDATION_SHA, Evaluation, production_snapshot, staging_decision
from src.config import SCHEMA_VERSION
from src.integrity import DataManifest, IntegrityError
from src.metrics import evaluate
from src.prepare_data import json_bytes
from src.train_candidate import REPORTS, assert_cycle_artifacts, execute


def test_admission_uses_binary_metrics_and_full_auc_tolerance() -> None:
    truth = [0, 0, 1, 1]
    perfect = np.array([0.1, 0.2, 0.7, 0.8])
    imperfect = np.array([0.1, 0.8, 0.4, 0.9])
    worse, better = evaluate(truth, imperfect), evaluate(truth, perfect)
    accepted = staging_decision(Evaluation(worse, better, imperfect, perfect), 0.02, {"data": True})
    rejected = staging_decision(Evaluation(better, worse, perfect, imperfect), 0.02, {"data": True})
    assert accepted["eligible_for_staging"]
    assert not rejected["eligible_for_staging"]
    assert rejected["reasons"] == ["f1_not_below_baseline", "roc_auc_within_tolerance"]
    assert better.confusion_matrix == [[2, 0], [0, 2]]


def arguments(tmp_path: Path, scenario: str) -> argparse.Namespace:
    return argparse.Namespace(
        project_root=tmp_path,
        scenario=scenario,
        expected_check_id="now",
        retraining_id="cycle-1",
        configuration=Path("automl.json"),
        tracking_uri="http://example.invalid",
    )


def test_no_drift_skips_automl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.train_candidate.verify_trigger",
        lambda *args: SimpleNamespace(decision={"retraining_required": False}),
    )
    monkeypatch.setattr(
        "src.train_candidate.train_cycle", lambda *args: pytest.fail("AutoML was called")
    )
    assert execute(arguments(tmp_path, "no_drift"))["status"] == "skipped"
    assert not (tmp_path / "models").exists()


def test_retry_reuses_completed_cycle_and_rejects_corrupt_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "automl.json"
    config.write_bytes(Path("config/automl.json").read_bytes())
    trigger = SimpleNamespace(decision={"retraining_required": True}, expected_check_id="now")
    monkeypatch.setattr("src.train_candidate.verify_trigger", lambda *args: trigger)
    monkeypatch.setattr("src.train_candidate.git_provenance", lambda *args: {"git_sha": "commit"})
    monkeypatch.setattr(
        "src.train_candidate.load_training_data",
        lambda *args: SimpleNamespace(training_fingerprint="training"),
    )
    calls = []

    def training(root: Path, *args: Any) -> dict[str, object]:
        calls.append(args[-1])
        reports = REPORTS / "cycle-1" / args[-1]
        (root / reports).mkdir(parents=True)
        (root / reports / "training_manifest.json").write_bytes(
            json_bytes({"training_fingerprint": "training"})
        )
        return {
            "status": "completed",
            "reports": reports.as_posix(),
            "identity": args[-2],
            "retraining_id": "cycle-1",
            "check_id": "now",
            "training_fingerprint": "training",
        }

    monkeypatch.setattr("src.train_candidate.train_cycle", training)
    monkeypatch.setattr("src.train_candidate.assert_cycle_artifacts", lambda *args: None)
    args = arguments(tmp_path, "contact_drift")
    folder = tmp_path / REPORTS / "cycle-1"
    folder.mkdir(parents=True)
    (folder / "execution_result.json").write_bytes(b'{"status":"completed"}')
    assert execute(args)["reused"] is False
    monkeypatch.setattr("src.train_candidate.git_provenance", lambda *args: {"git_sha": "later"})
    reused = execute(args)
    assert reused["reused"] is True
    assert reused["identity"]["git_sha"] == "commit"
    assert len(calls) == 1
    monkeypatch.setattr(
        "src.train_candidate.load_training_data",
        lambda *args: SimpleNamespace(training_fingerprint="changed"),
    )
    with pytest.raises(IntegrityError, match="different labelled data"):
        execute(args)
    monkeypatch.setattr(
        "src.train_candidate.load_training_data",
        lambda *args: SimpleNamespace(training_fingerprint="training"),
    )
    trigger.decision["changed"] = True
    with pytest.raises(IntegrityError, match="different inputs"):
        execute(args)
    del trigger.decision["changed"]
    monkeypatch.setattr("src.train_candidate.assert_cycle_artifacts", assert_cycle_artifacts)
    with pytest.raises(IntegrityError, match="no artifact manifest"):
        execute(args)
    assert json.loads((folder / "execution_result.json").read_bytes())["status"] == "failed"


def test_production_snapshot_is_read_only_and_detects_wrong_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "model.pkl"
    checkpoint.write_bytes(b"immutable production")
    version = SimpleNamespace(
        version="1",
        status="READY",
        current_stage="Production",
        run_id="source",
        source="runs:/source/model",
        tags={
            "dataset": "bank-marketing",
            "schema_version": SCHEMA_VERSION,
            "data_fingerprint": "data",
            "threshold": "0.5",
            "positive_class": "1",
            "source_run_id": "source",
        },
    )
    extra = SimpleNamespace(version="2", current_stage="Staging")
    reads = SimpleNamespace(
        search_model_versions=lambda *_: [version, extra],
        get_model_version=lambda *_: version,
        get_registered_model=lambda *_: SimpleNamespace(aliases={"champion": "1"}),
        get_run=lambda *_: SimpleNamespace(
            info=SimpleNamespace(status="FINISHED", artifact_uri="runs:/source"),
            data=SimpleNamespace(params={"validation_sha256": "validation"}),
        ),
    )
    monkeypatch.setattr(
        "src.registry.mlflow.artifacts.download_artifacts", lambda **_: str(checkpoint)
    )
    manifest = DataManifest(tmp_path, "data", "", {VALIDATION_SHA: "validation"}, {})
    snapshot = production_snapshot(reads, manifest)
    assert snapshot == production_snapshot(reads, manifest)
    extra.current_stage = "Production"
    with pytest.raises(IntegrityError, match="exactly one Production"):
        production_snapshot(reads, manifest)
    extra.current_stage = "Archived"
    reads.get_registered_model = lambda *_: SimpleNamespace(aliases={"champion": "2"})
    with pytest.raises(IntegrityError, match="champion"):
        production_snapshot(reads, manifest)
