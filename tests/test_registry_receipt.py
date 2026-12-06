"""Проверки записей цикла без доступа к данным A/B."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.candidate import VALIDATION_SHA
from src.config import PROCESSED_DIR
from src.download_data import sha256
from src.drift_scenarios import POOL_CSV
from src.integrity import DataManifest, fingerprint
from src.manage_registry import main as manage_main
from src.prepare_data import json_bytes
from src.registry import RegistryError
from src.registry_receipt import (
    PREREQUISITES,
    THRESHOLDS,
    AdmissionRejected,
    check_serving_run,
    cycle_path,
    read_receipt,
    review_candidate,
)
from src.retraining_data import FINGERPRINT_FIELDS, STRATEGY

RUN = "a" * 32
ATTEMPT = "b" * 32
CYCLE = "fixture-cycle"


def write_cycle(
    root: Path,
    *,
    eligible: bool = True,
    incompatible: bool = False,
) -> DataManifest:
    reports = Path("reports/retraining") / CYCLE / ATTEMPT
    model = Path("models/candidates") / CYCLE / ATTEMPT / "best_model.pkl"
    config = {"threshold": 0.5, "include": ["lightgbm"]}
    identity = {
        "git_sha": "historical-git",
        "code_fingerprint": "historical-code",
        "configuration_fingerprint": fingerprint(config),
        "expected_check_id": "saved-check",
    }
    training: dict[str, Any] = dict.fromkeys(FINGERPRINT_FIELDS, "fixture")
    training.update(
        strategy=STRATEGY,
        data_fingerprint="wrong" if incompatible else "data",
        historical_sha256="historical",
        new_data_pool_sha256="pool",
        disjoint_by_row_and_group=True,
    )
    digest = fingerprint(training)
    training.update(identity, training_fingerprint=digest)
    meta = {
        **identity,
        "training_fingerprint": digest,
        "model_sha256": sha256(b"local pickle"),
        "threshold": 0.5,
        "algorithm": "lightgbm",
    }
    baseline = {
        "version": "1",
        "run_id": "baseline",
        "tags": {"data_fingerprint": "data"},
        "stage": "Production",
        "status": "READY",
        "champion": "1",
    }
    decision = {
        "eligible_for_staging": eligible,
        "reasons": [],
        "checks": {
            **PREREQUISITES,
            "f1_not_below_baseline": True,
            "roc_auc_within_tolerance": True,
        },
        "configured_thresholds": THRESHOLDS,
        "validation_sha256": "validation",
        "training_fingerprint": digest,
        "data_fingerprint": "data",
        "baseline_version": "1",
        "baseline_run_id": "baseline",
        "candidate_run_id": RUN,
        "candidate_metrics": {"f1": 0.5, "roc_auc": 0.6, "recall": 0.7},
    }
    serving = {
        "serving_run_id": RUN,
        "model_uri": f"runs:/{RUN}/serving_model",
        "mlflow_model_sha256": "c" * 64,
        "experiment_id": "3",
    }
    documents = {
        "training_manifest.json": training,
        "candidate_metadata.json": meta,
        "staging_decision.json": decision,
        "tracking.json": serving,
        "production_snapshot.json": baseline,
        "automl_config.json": config,
    }
    contents = {reports / name: json_bytes(doc) for name, doc in documents.items()}
    contents[model] = b"local pickle"
    for path, content in contents.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(content)
    receipt = {
        "status": "completed",
        "retraining_id": CYCLE,
        "attempt_id": ATTEMPT,
        "check_id": "saved-check",
        "reports": reports.as_posix(),
        "identity": identity,
        "training_fingerprint": digest,
        "serving": serving,
        "eligible_for_staging": eligible,
        "artifacts": {path.as_posix(): sha256(data) for path, data in contents.items()},
    }
    for name in ("completed.json", "execution_result.json"):
        (root / reports.parent / name).write_bytes(json_bytes(receipt))
    return DataManifest(
        root,
        "data",
        "source",
        {
            VALIDATION_SHA: "validation",
            POOL_CSV: "pool",
            (PROCESSED_DIR / "historical_train.csv").as_posix(): "historical",
        },
        {},
    )


def test_completed_receipt_keeps_historical_identity_and_does_not_read_holdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = write_cycle(tmp_path)
    original = Path.read_bytes

    def guarded(path: Path) -> bytes:
        assert "holdout" not in path.parts
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    receipt = read_receipt(tmp_path, CYCLE, manifest)
    assert receipt.run_id == RUN and receipt.check_id == "saved-check"
    assert receipt.tags["git_sha"] == "historical-git"
    receipt.local_model.write_bytes(b"damaged")
    with pytest.raises(RegistryError, match="SHA-256 mismatch"):
        read_receipt(tmp_path, CYCLE, manifest)
    (tmp_path / "reports/retraining" / CYCLE / "execution_result.json").write_text(
        '{"status":"failed"}'
    )
    with pytest.raises(RegistryError, match="do not match"):
        read_receipt(tmp_path, CYCLE, manifest)


def test_receipt_rejects_incompatible_training_and_ineligible_model(tmp_path: Path) -> None:
    manifest = write_cycle(tmp_path, incompatible=True)
    with pytest.raises(RegistryError, match="fingerprint"):
        read_receipt(tmp_path, CYCLE, manifest)
    manifest = write_cycle(tmp_path, eligible=False)
    with pytest.raises(AdmissionRejected):
        read_receipt(tmp_path, CYCLE, manifest)


def test_receipt_rejects_stale_production(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = write_cycle(tmp_path)
    monkeypatch.setattr("src.registry_receipt.production_snapshot", lambda *_: {"version": "2"})
    with pytest.raises(RegistryError, match="stale Production"):
        review_candidate(
            tmp_path, SimpleNamespace(), manifest, read_receipt(tmp_path, CYCLE, manifest)
        )


@pytest.mark.parametrize(
    ("status", "role", "digest", "error"),
    [
        ("RUNNING", "serving", "c" * 64, "FINISHED"),
        ("FINISHED", "comparison", "c" * 64, "FINISHED"),
        ("FINISHED", "serving", "d" * 64, "SHA-256"),
        ("FINISHED", "serving", "c" * 64, None),
    ],
)
def test_serving_run_integrity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    role: str,
    digest: str,
    error: str | None,
) -> None:
    receipt = read_receipt(tmp_path, CYCLE, write_cycle(tmp_path))
    run: Any = SimpleNamespace(
        info=SimpleNamespace(
            status=status, experiment_id="3", artifact_uri="mlflow-artifacts:/3/run"
        ),
        data=SimpleNamespace(
            tags={**receipt.tags, "artifact_role": role},
            metrics={"b_f1": 0.5, "b_roc_auc": 0.6, "b_recall": 0.7},
        ),
    )
    client = SimpleNamespace(get_run=lambda _: run)
    monkeypatch.setattr("src.registry_receipt.validate_signature", lambda _: None)
    monkeypatch.setattr("src.registry_receipt.tracking_checksum", lambda _: digest)
    if error:
        with pytest.raises(RegistryError, match=error):
            check_serving_run(client, receipt)
    else:
        assert check_serving_run(client, receipt) == "mlflow-artifacts:/3/run/serving_model"


def test_cycle_path_rejects_escape_and_deleted_run(tmp_path: Path) -> None:
    with pytest.raises(RegistryError, match="escapes"):
        cycle_path(tmp_path, Path("../outside.json"))
    receipt = read_receipt(tmp_path, CYCLE, write_cycle(tmp_path))
    deleted_run: Any = SimpleNamespace(
        info=SimpleNamespace(
            status="FINISHED",
            lifecycle_stage="deleted",
            experiment_id="3",
            artifact_uri="mlflow-artifacts:/3/run",
        ),
        data=SimpleNamespace(
            tags={**receipt.tags, "artifact_role": "serving"},
            metrics={"b_f1": 0.5, "b_roc_auc": 0.6, "b_recall": 0.7},
        ),
    )
    with pytest.raises(RegistryError, match="FINISHED serving Run"):
        check_serving_run(SimpleNamespace(get_run=lambda _: deleted_run), receipt)


def test_manage_registry_statuses_and_stale_result_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    (tmp_path / "config").mkdir()
    (tmp_path / "config/registry.json").write_bytes(Path("config/registry.json").read_bytes())
    manifest = write_cycle(tmp_path)
    monkeypatch.setattr("src.manage_registry.MlflowClient", lambda **_: SimpleNamespace())
    monkeypatch.setattr("src.manage_registry.read_manifest", lambda *_: manifest)
    monkeypatch.setattr("src.manage_registry.state", lambda *_: {"versions": []})
    monkeypatch.setattr("src.manage_registry.review_candidate", lambda *_: "reviewed")
    reused_flag = False
    monkeypatch.setattr(
        "src.manage_registry.register_reviewed",
        lambda *_: (
            {"state": {"after": True}, "candidate": {"v": "2"}, "verification": {"2": {}}},
            reused_flag,
        ),
    )

    assert (
        manage_main(
            [
                "--project-root",
                str(tmp_path),
                "--tracking-uri",
                "http://127.0.0.1:5000",
                "register-candidate",
                "--retraining-id",
                CYCLE,
            ]
        )
        == 0
    )
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "completed"

    reused_flag = True
    assert (
        manage_main(
            [
                "--project-root",
                str(tmp_path),
                "--tracking-uri",
                "http://127.0.0.1:5000",
                "register-candidate",
                "--retraining-id",
                CYCLE,
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "reused"

    def fail_review(*_: Any) -> None:
        raise RuntimeError("broken connection")

    monkeypatch.setattr("src.manage_registry.review_candidate", fail_review)
    assert (
        manage_main(
            [
                "--project-root",
                str(tmp_path),
                "--tracking-uri",
                "http://127.0.0.1:5000",
                "register-candidate",
                "--retraining-id",
                CYCLE,
            ]
        )
        == 1
    )
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "failed"
    saved = json.loads((tmp_path / "reports/registry/registration_result.json").read_bytes())
    assert saved["status"] == "failed"

    def reject_review(*_: Any) -> None:
        raise AdmissionRejected("Candidate did not pass")

    monkeypatch.setattr("src.manage_registry.review_candidate", reject_review)
    assert (
        manage_main(
            [
                "--project-root",
                str(tmp_path),
                "--tracking-uri",
                "http://127.0.0.1:5000",
                "register-candidate",
                "--retraining-id",
                CYCLE,
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "rejected"
