import os
from dataclasses import replace
from pathlib import Path

import mlflow
import pandas as pd
import pytest

from src.automl import (
    AuditedFolds,
    internal_split,
    pycaret_frame,
    rank_models,
    read_automl_config,
    run_automl,
)
from src.baseline import assert_predictions, feature_frame
from src.data import prepare_records
from src.schema import FEATURE_COLUMNS, read_raw_csv


def test_group_split_and_cv_index_alignment(raw_csv: bytes) -> None:
    config = read_automl_config(Path("config/automl.json"))
    frame, _ = prepare_records(read_raw_csv(raw_csv), "a" * 64)
    train, holdout = internal_split(frame, config)
    assert not set(train.index) & set(holdout.index)
    assert not set(train["feature_group_id"]) & set(holdout["feature_group_id"])
    assert len(train) + len(holdout) == len(frame)
    features = pycaret_frame(train).drop(columns="y")
    assert tuple(features.columns) == FEATURE_COLUMNS
    assert str(features.dtypes["job"]) == "object"
    audit = AuditedFolds(train, config)
    folds = list(audit.split(features, train["y"], train["feature_group_id"]))
    assert audit.split_calls == 1
    for fit, held in folds:
        assert set(train.iloc[fit]["y"]) == set(train.iloc[held]["y"]) == {0, 1}
        assert not set(train.iloc[fit]["feature_group_id"]) & set(
            train.iloc[held]["feature_group_id"]
        )
    with pytest.raises(ValueError, match="fold_groups"):
        list(audit.split(features.iloc[::-1], train["y"], train["feature_group_id"]))


def test_leaderboard_f1_ties_resolve_in_declared_order() -> None:
    table = pd.DataFrame(
        {"Accuracy": [0.99, 0.95, 0.75], "F1": [0.2, 0.6, 0.6]}, index=["lr", "rf", "dt"]
    )
    ranked = rank_models(table, ("lr", "dt", "rf"))
    assert ranked["algorithm"].tolist() == ["dt", "rf", "lr"]
    with pytest.raises(ValueError, match="all requested"):
        rank_models(table.iloc[:2], ("lr", "dt", "rf"))


@pytest.mark.integration
@pytest.mark.skipif(
    os.name == "nt", reason="PyCaret integration runs in the separate WSL environment"
)
def test_pycaret_finalization_and_local_serving_roundtrip(
    tmp_path: Path,
    raw_csv: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(read_automl_config(Path("config/automl.json")), include=("lr", "dt"))
    monkeypatch.chdir(tmp_path)
    uri = "sqlite:///candidate-test.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    frame, _ = prepare_records(read_raw_csv(raw_csv), "a" * 64)
    result = run_automl(
        frame,
        config,
        {"retraining_id": "pytest", "attempt_id": "isolated"},
        tmp_path / "best_model.pkl",
        tmp_path / "pycaret.log",
    )
    assert result.selected in config.include
    assert result.split["cv_split_calls"] == 2
    assert set(result.cv_results["algorithm"]) == set(config.include)
    assert_predictions(result.finalized, result.reloaded, feature_frame(frame))
    assert (tmp_path / "best_model.pkl").exists()
    with mlflow.start_run(run_name="isolated serving"):
        model = mlflow.sklearn.log_model(result.reloaded, "model", pip_requirements=[])
    loaded = mlflow.sklearn.load_model(model.model_uri)
    assert_predictions(result.reloaded, loaded, feature_frame(frame))
    assert mlflow.active_run() is None
