"""Проверка жизненного цикла на отдельном MLflow с временной SQLite."""

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlflow
import pytest
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.baseline import build_pipeline, feature_frame
from src.candidate import VALIDATION_SHA, evaluate_models, production_snapshot
from src.config import SCHEMA_VERSION
from src.data import prepare_records
from src.inference import predict_registered
from src.integrity import DataManifest
from src.manage_registry import main as manage_main
from src.registry import MODEL_NAME, RegistryError, tracking_checksum, versions_for
from src.registry_lifecycle import RegistryLifecycle, ReleaseBinding, topology
from src.registry_receipt import Receipt, ReviewedCandidate, load_object
from src.registry_registration import register_reviewed, wait_ready
from src.schema import read_raw_csv


def isolated_candidate(
    root: Path, client: MlflowClient, raw_csv: bytes
) -> tuple[DataManifest, ReviewedCandidate]:
    validation, _ = prepare_records(read_raw_csv(raw_csv), "0" * 64)
    features = feature_frame(validation)
    manifest = DataManifest(root, "data", "", {VALIDATION_SHA: "fixture"}, {})
    a = build_pipeline({"n_estimators": 3, "random_state": 42, "n_jobs": 1})
    b = build_pipeline({"n_estimators": 3, "random_state": 42, "n_jobs": 1})
    b.set_params(classifier=LGBMClassifier(n_jobs=1, verbosity=-1, n_estimators=3))
    for model in (a, b):
        model.fit(features, validation["y"])

    experiment = client.create_experiment("registry-isolated")
    client.create_registered_model(MODEL_NAME)
    common = {
        "dataset": "bank-marketing",
        "data_fingerprint": "data",
        "schema_version": SCHEMA_VERSION,
        "positive_class": "1",
        "threshold": "0.5",
        "validation_sha256": "fixture",
    }
    with mlflow.start_run(experiment_id=experiment) as run:
        mlflow.log_param("validation_sha256", "fixture")
        mlflow.sklearn.log_model(
            a,
            "model",
            signature=infer_signature(features, a.predict(features)),
            pip_requirements=[],
        )
        a_run = run.info.run_id
    source = client.get_run(a_run).info.artifact_uri + "/model"
    av = client.create_model_version(
        MODEL_NAME, source, run_id=a_run, tags={**common, "source_run_id": a_run}
    )
    client.transition_model_version_stage(MODEL_NAME, av.version, "Production")
    client.set_registered_model_alias(MODEL_NAME, "champion", av.version)
    baseline = production_snapshot(client, manifest)
    with mlflow.start_run(experiment_id=experiment) as run:
        logged = mlflow.sklearn.log_model(
            b,
            "serving_model",
            signature=infer_signature(features, b.predict(features)),
            pip_requirements=[],
        )
        b_run = run.info.run_id
    source = client.get_run(b_run).info.artifact_uri + "/serving_model"
    digest = tracking_checksum(logged.model_uri + "/model.pkl")
    tags = {
        **common,
        "model_role": "candidate",
        "training_fingerprint": "a" * 64,
        "model_sha256": digest,
        "source_run_id": b_run,
        "serving_uri": logged.model_uri,
        "retraining_id": "fixture",
        "eligible_for_staging": "true",
        "baseline_version": str(av.version),
        "baseline_run_id": a_run,
    }
    receipt = Receipt(
        "fixture",
        "attempt",
        "check",
        b_run,
        logged.model_uri,
        digest,
        experiment,
        root / "unused.pkl",
        tags,
        baseline,
        {},
        "git",
        "code",
    )
    example = dict(features.iloc[0].to_dict())
    return manifest, ReviewedCandidate(
        receipt,
        source,
        a,
        b,
        features,
        evaluate_models(a, b, validation, 0.5),
        example,
    )


class FixtureVerifier:
    def __init__(self, expected: ReleaseBinding) -> None:
        self.expected = expected

    def verify(self, decision_id: str, binding: ReleaseBinding) -> None:
        if decision_id != "test-approved" or binding != self.expected:
            raise RegistryError("Stale or invalid isolated A/B evidence")


def test_wait_ready_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    pending = SimpleNamespace(status="PENDING_REGISTRATION")
    ready = SimpleNamespace(status="READY")
    replies = iter((pending, ready))
    client = SimpleNamespace(get_model_version=lambda *_: next(replies))
    monkeypatch.setattr("src.registry_registration.time.sleep", lambda _: None)
    assert wait_ready(client, "2", 1) is ready
    with pytest.raises(RegistryError, match="did not reach READY"):
        wait_ready(SimpleNamespace(get_model_version=lambda *_: pending), "2", 0)


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="Run the isolated tracking server in WSL or Linux")
def test_isolated_registration_and_lifecycle(
    tmp_path: Path,
    tracking_server: str,
    monkeypatch: pytest.MonkeyPatch,
    raw_csv: bytes,
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_server)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", tracking_server)
    client = MlflowClient(tracking_uri=tracking_server, registry_uri=tracking_server)
    manifest, reviewed = isolated_candidate(tmp_path, client, raw_csv)

    def no_stage(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError("lost before stage transition")

    with monkeypatch.context() as fault:
        fault.setattr(client, "transition_model_version_stage", no_stage)
        with pytest.raises(ConnectionError):
            register_reviewed(client, manifest, reviewed, 10)
    assert topology(client) == {
        "stage": {"1": "Production", "2": "None"},
        "alias": {"champion": "1"},
    }
    result, reused = register_reviewed(client, manifest, reviewed, 10)
    assert result["candidate"]["version"] == "2" and not reused
    assert register_reviewed(client, manifest, reviewed, 10)[1]
    assert len(versions_for(client)) == 2
    staging = topology(client)
    assert staging == {
        "stage": {"1": "Production", "2": "Staging"},
        "alias": {"champion": "1", "challenger": "2"},
    }
    assert production_snapshot(client, manifest) == reviewed.receipt.baseline
    for selector, number in (("1", "1"), ("champion", "1"), ("2", "2"), ("challenger", "2")):
        prediction, version, threshold = predict_registered(
            reviewed.example, selector, tracking_server
        )
        assert version == number and threshold == 0.5
        assert 0 <= prediction["probability_yes"] <= 1

    monkeypatch.setattr("src.manage_registry.read_manifest", lambda *_: manifest)
    for cli_args in (
        ["list"],
        ["status"],
        ["verify", "--version", "2"],
        ["verify", "--version", "challenger"],
    ):
        assert (
            manage_main(
                ["--project-root", str(tmp_path), "--tracking-uri", tracking_server, *cli_args]
            )
            == 0
        )

    other = replace(
        reviewed,
        receipt=replace(
            reviewed.receipt,
            retraining_id="other-cycle",
            run_id="f" * 32,
            tags={
                **reviewed.receipt.tags,
                "retraining_id": "other-cycle",
                "source_run_id": "f" * 32,
            },
        ),
        artifact_source="mlflow-artifacts:/other/serving_model",
    )
    with pytest.raises(RegistryError, match="Unexpected Staging"):
        register_reviewed(client, manifest, other, 10)
    assert topology(client) == staging

    binding = ReleaseBinding(
        "1",
        "2",
        reviewed.receipt.baseline["model_sha256"],
        reviewed.receipt.serving_sha,
        "data",
        "a" * 64,
        "b" * 64,
        "c" * 64,
    )
    locked = RegistryLifecycle(tmp_path, client, "data")
    with pytest.raises(RegistryError, match="independent A/B"):
        locked.promote("denied", "test-approved", binding)
    lifecycle = RegistryLifecycle(tmp_path, client, "data", FixtureVerifier(binding))
    with pytest.raises(RegistryError, match="stale"):
        lifecycle.promote("stale", "test-approved", replace(binding, production_version="3"))
    with pytest.raises(RegistryError, match="Stale"):
        lifecycle.promote(
            "wrong-config", "test-approved", replace(binding, experiment_config_sha256="e" * 64)
        )
    assert topology(client) == staging

    alias = client.set_registered_model_alias

    def alias_then_fail(*args: Any) -> None:
        alias(*args)
        raise ConnectionError("API applied alias but lost response")

    with monkeypatch.context() as fault:
        fault.setattr(client, "set_registered_model_alias", alias_then_fail)
        with pytest.raises(ConnectionError, match="lost response"):
            lifecycle.promote("promote-b", "test-approved", binding)
    journal = load_object(tmp_path / "reports/registry/lifecycle/promote-b.json")
    assert journal["pending"] and journal["applied"] == 2
    with pytest.raises(RegistryError, match="Unfinished lifecycle"):
        lifecycle.reject("other", "2", "parallel operation")
    client.set_registered_model_alias(MODEL_NAME, "unexpected", "1")
    with pytest.raises(RegistryError, match="diverged"):
        lifecycle.promote("promote-b", "test-approved", binding)
    client.delete_registered_model_alias(MODEL_NAME, "unexpected")
    promoted = lifecycle.promote("promote-b", "test-approved", binding)
    assert promoted["after"] == {
        "stage": {"1": "Archived", "2": "Production"},
        "alias": {"champion": "2"},
    }
    assert lifecycle.promote("promote-b", "test-approved", binding)["reused"]

    with pytest.raises(RegistryError, match="reason"):
        lifecycle.rollback("undo", "2", "promote-b", " ")
    with monkeypatch.context() as fault:
        fault.setattr(client, "transition_model_version_stage", no_stage)
        with pytest.raises(ConnectionError, match="before stage transition"):
            lifecycle.rollback("undo", "2", "promote-b", "fixture rollback")
    rolled_back = lifecycle.rollback("undo", "2", "promote-b", "fixture rollback")
    assert rolled_back["after"] == {
        "stage": {"1": "Production", "2": "Archived"},
        "alias": {"champion": "1"},
    }
    assert lifecycle.rollback("undo", "2", "promote-b", "fixture rollback")["reused"]
    assert len(versions_for(client)) == 2

    # Only in this fixture: bring the candidate back to Staging to exercise rejection.
    client.transition_model_version_stage(MODEL_NAME, "2", "Staging")
    client.set_registered_model_alias(MODEL_NAME, "challenger", "2")
    rejected = lifecycle.reject("reject-b", "2", "Independent test fixture failed")
    assert rejected["after"] == rolled_back["after"]
    assert lifecycle.reject("reject-b", "2", "Independent test fixture failed")["reused"]
    assert production_snapshot(client, manifest) == reviewed.receipt.baseline
