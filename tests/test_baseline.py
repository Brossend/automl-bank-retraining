import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from src.baseline import assert_predictions, build_pipeline, cv_folds, feature_frame, save_pipeline
from src.data import prepare_records
from src.inference import predict
from src.metrics import decisions, evaluate, probability_yes
from src.power import candidate_rates, expected_f1, power_report
from src.registry import ALIAS, MODEL_NAME, RegistryError, register_baseline
from src.schema import FEATURE_COLUMNS, SchemaError, prediction_frame, read_raw_csv


def test_metrics_and_undefined_values() -> None:
    quality = evaluate([0, 0, 1, 1], np.array([0.1, 0.6, 0.4, 0.9]))
    assert quality.confusion_matrix == [[1, 1], [1, 1]]
    assert quality.scores == pytest.approx(
        {
            "accuracy": 0.5,
            "balanced_accuracy": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "roc_auc": 0.75,
            "average_precision": 5 / 6,
        }
    )
    undefined = evaluate([0, 0], np.array([0.1, 0.2]))
    assert undefined.confusion_matrix == [[2, 0], [0, 0]]
    for key in ("precision", "recall", "f1", "balanced_accuracy", "roc_auc", "average_precision"):
        assert undefined.scores[key] is None
    assert evaluate([0, 1], np.array([0.1, 0.2])).scores["f1"] == 0
    assert decisions(np.array([0.49, 0.50]), 0.5).tolist() == [0, 1]


class ReversedClasses:
    classes_ = np.array([1, 0])

    def predict_proba(self, entries: object) -> NDArray[np.float64]:
        return np.array([[0.76, 0.24]])


def test_probability_uses_positive_class_index() -> None:
    assert probability_yes(ReversedClasses(), None).tolist() == [0.76]


@pytest.fixture
def trained_fixture(raw_csv: bytes) -> tuple[Pipeline, dict[str, object]]:
    records, _ = prepare_records(read_raw_csv(raw_csv), "0" * 64)
    features = feature_frame(records)
    assert tuple(features.columns) == FEATURE_COLUMNS
    model = build_pipeline({"n_estimators": 3, "random_state": 42, "n_jobs": 1})
    model.fit(features, records["y"])
    return model, dict(json.loads(features.iloc[0].to_json()))


def test_group_cv_keeps_duplicate_features_in_one_fold(raw_csv: bytes) -> None:
    train, _ = prepare_records(read_raw_csv(raw_csv), "0" * 64)
    folds = list(cv_folds(train, {"n_splits": 5, "shuffle": True, "random_state": 42}))
    assert len(folds) == 5
    assert sorted(int(row) for _, valid in folds for row in valid) == list(range(len(train)))
    for fit, valid in folds:
        assert not set(train.iloc[fit]["feature_group_id"]) & set(
            train.iloc[valid]["feature_group_id"]
        )


def test_pipeline_sets_preprocessing_and_serialization(
    trained_fixture: tuple[Pipeline, dict[str, object]], tmp_path: Path
) -> None:
    model, payload = trained_fixture
    assert tuple(model.classes_) == (0, 1)
    assert (
        model.named_steps["preprocessing"].named_transformers_["categorical"].handle_unknown
        == "ignore"
    )
    frame = prediction_frame({**payload, "job": "student"})
    assert frame["balance"].iat[0] == -100
    assert frame["pdays"].iat[0] == -1
    assert frame["contact"].iat[0] == "unknown"
    assert model.predict_proba(frame).shape == (1, 2)
    path = tmp_path / "baseline.joblib"
    save_pipeline(model, path, frame)
    loaded = joblib.load(path)
    assert_predictions(model, loaded, frame)
    assert predict(model, payload, 0.5) == predict(loaded, payload, 0.5)


@pytest.mark.parametrize(
    "changes",
    [{"duration": 7}, {"y": 0}, {"row_id": "id"}, {"age": True}, {"pdays": "-1"}, {"job": "new"}],
)
def test_invalid_inference_payload(
    trained_fixture: tuple[Pipeline, dict[str, object]], changes: dict[str, object]
) -> None:
    model, payload = trained_fixture
    with pytest.raises(SchemaError):
        predict(model, {**payload, **changes}, 0.5)
    with pytest.raises(SchemaError, match="Missing"):
        predict(model, {k: v for k, v in payload.items() if k != "age"}, 0.5)


@pytest.mark.integration
def test_initial_registry_and_repeated_registration(
    trained_fixture: tuple[Pipeline, dict[str, object]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    uri = "sqlite:///test-registry.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.create_experiment(
        "test-baseline", artifact_location=(tmp_path / "artifact").as_uri()
    )
    model, payload = trained_fixture
    frame = prediction_frame(payload)
    with mlflow.start_run(experiment_id=experiment) as run:
        serving = mlflow.sklearn.log_model(model, "model", pip_requirements=[])
    tags = {"baseline_fingerprint": "first", "threshold": "0.5"}
    version, created = register_baseline(
        client, serving.model_uri, run.info.run_id, tags, model, frame, tmp_path / "registry.lock"
    )
    assert created and str(version.version) == "1"
    assert version.status == "READY"
    assert version.current_stage == "Production"
    assert str(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version) == "1"
    repeated, created = register_baseline(
        client, serving.model_uri, "different-run", tags, model, frame, tmp_path / "registry.lock"
    )
    assert not created and repeated.run_id == run.info.run_id
    with pytest.raises(RegistryError, match="different data or configuration"):
        register_baseline(
            client,
            serving.model_uri,
            "different-run",
            {**tags, "baseline_fingerprint": "changed"},
            model,
            frame,
            tmp_path / "registry.lock",
        )
    assert len(client.search_model_versions(f"name = '{MODEL_NAME}'")) == 1
    assert str(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version) == "1"


def test_power_scenarios_target_the_same_delta() -> None:
    for mode in ("recall_only", "fpr_only", "mixed"):
        rates = candidate_rates(0.12, 0.53, 0.13, 0.03, mode)
        assert expected_f1(0.12, *rates) - expected_f1(0.12, 0.53, 0.13) == pytest.approx(0.03)
    matrix = [[3465, 526], [252, 282]]
    assert json.dumps(power_report(matrix), allow_nan=False) == json.dumps(
        power_report(matrix), allow_nan=False
    )
