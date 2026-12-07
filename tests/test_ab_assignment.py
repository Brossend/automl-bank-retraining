"""Модульные тесты конфигурации экспериментов и детерминированной SHA-256 маршрутизации."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import mlflow.tracking._model_registry.utils as mr_utils
import mlflow.tracking._tracking_service.utils as ts_utils
import pytest

from src.ab_assignment import assign_group, compute_bucket
from src.ab_config import (
    ABConfigError,
    ExperimentConfig,
    build_experiment_config,
    build_stage9_evaluation_draft,
    load_router_settings,
)
from src.ab_store import ABStore, ExperimentConflictError
from src.config import SCHEMA_VERSION
from src.manage_ab import main as manage_ab_main
from src.metrics import POSITIVE_CLASS
from src.registry import MODEL_NAME


@pytest.fixture(autouse=True)
def _restore_mlflow_uris() -> Iterator[None]:
    prev_t = ts_utils._tracking_uri
    prev_r = mr_utils._registry_uri
    try:
        yield
    finally:
        ts_utils._tracking_uri = prev_t
        mr_utils._registry_uri = prev_r


DATA_FINGERPRINT = "e9a65db7fbf2a6abc672cd8a870c8e8f4940ff0fa1c33a63df8f6b9810f490f2"


def _sample_config(
    *,
    experiment_id: str = "demo-50-50",
    experiment_type: str = "demonstration",
    weight_a: int = 50,
    weight_b: int = 50,
    seed: int = 42,
) -> ExperimentConfig:
    return build_experiment_config(
        experiment_id=experiment_id,
        experiment_type=experiment_type,
        model_name=MODEL_NAME,
        production_version="1",
        candidate_version="2",
        production_run_id="a" * 32,
        candidate_run_id="b" * 32,
        production_sha256="c" * 64,
        candidate_sha256="d" * 64,
        data_fingerprint=DATA_FINGERPRINT,
        training_fingerprint="e" * 64,
        traffic_weight_a=weight_a,
        traffic_weight_b=weight_b,
        assignment_seed=seed,
    )


def test_router_settings_loads_repo_config() -> None:
    root = Path(__file__).resolve().parents[1]
    settings = load_router_settings(root)
    assert settings.model_name == MODEL_NAME
    assert settings.data_fingerprint == DATA_FINGERPRINT
    assert settings.schema_version == SCHEMA_VERSION
    assert settings.positive_class == POSITIVE_CLASS
    assert settings.threshold == 0.5
    assert settings.assignment_seed == 42
    assert settings.assignment_algorithm == "sha256_mod_10000"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weight_a": 0, "weight_b": 99},
        {"weight_a": True, "weight_b": 99},
        {"weight_a": 60, "weight_b": 60},
        {"weight_a": -10, "weight_b": 110},
        {"experiment_type": "shadow"},
        {"experiment_type": "evaluation", "weight_a": 70, "weight_b": 30},
        {"experiment_type": "evaluation", "seed": 7},
    ],
)
def test_build_experiment_config_rejects_invalid_variants(kwargs: dict[str, object]) -> None:
    with pytest.raises(ABConfigError):
        _sample_config(**kwargs)  # type: ignore[arg-type]


def test_build_experiment_config_rejects_non_numeric_or_equal_versions() -> None:
    with pytest.raises(ABConfigError):
        build_experiment_config(
            experiment_id="bad-versions",
            experiment_type="demonstration",
            model_name=MODEL_NAME,
            production_version="1",
            candidate_version="1",
            production_run_id="a" * 32,
            candidate_run_id="b" * 32,
            production_sha256="c" * 64,
            candidate_sha256="d" * 64,
            data_fingerprint=DATA_FINGERPRINT,
            training_fingerprint="e" * 64,
        )
    with pytest.raises(ABConfigError):
        build_experiment_config(
            experiment_id="alias-version",
            experiment_type="demonstration",
            model_name=MODEL_NAME,
            production_version="champion",
            candidate_version="2",
            production_run_id="a" * 32,
            candidate_run_id="b" * 32,
            production_sha256="c" * 64,
            candidate_sha256="d" * 64,
            data_fingerprint=DATA_FINGERPRINT,
            training_fingerprint="e" * 64,
        )


def test_config_fingerprint_is_deterministic_and_excludes_timestamps() -> None:
    cfg_first = _sample_config()
    cfg_second = _sample_config()
    assert cfg_first.config_fingerprint == cfg_second.config_fingerprint
    assert len(cfg_first.config_fingerprint) == 64

    doc_created = cfg_first.public_document(status="created")
    doc_active = cfg_first.public_document(status="active")
    assert doc_created["config_fingerprint"] == doc_active["config_fingerprint"]


def test_deterministic_hashing_within_and_across_processes() -> None:
    cfg = _sample_config()
    first = assign_group(cfg, "unit-42")
    second = assign_group(cfg, "unit-42")
    assert first == second

    code = (
        "import json; from src.ab_assignment import compute_bucket; "
        "print(json.dumps([compute_bucket('demo-50-50', 42, f'unit-{i}') for i in range(10)]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == [
        compute_bucket("demo-50-50", 42, f"unit-{i}") for i in range(10)
    ]

    # Смена experiment_id или seed меняет разбиение бакетов.
    buckets_exp1 = [compute_bucket("exp-one", 42, f"u-{i}") for i in range(25)]
    buckets_exp2 = [compute_bucket("exp-two", 42, f"u-{i}") for i in range(25)]
    buckets_seed9 = [compute_bucket("exp-one", 9, f"u-{i}") for i in range(25)]
    assert buckets_exp1 != buckets_exp2
    assert buckets_exp1 != buckets_seed9


@pytest.mark.parametrize(
    ("weight_a", "weight_b", "bucket", "expected_group", "expected_version"),
    [
        (50, 50, 0, "A", "1"),
        (50, 50, 4999, "A", "1"),
        (50, 50, 5000, "B", "2"),
        (50, 50, 9999, "B", "2"),
        (70, 30, 6999, "A", "1"),
        (70, 30, 7000, "B", "2"),
    ],
)
def test_bucket_cutoff_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    weight_a: int,
    weight_b: int,
    bucket: int,
    expected_group: str,
    expected_version: str,
) -> None:
    monkeypatch.setattr("src.ab_assignment.compute_bucket", lambda *_: bucket)
    cfg = _sample_config(weight_a=weight_a, weight_b=weight_b)
    assigned = assign_group(cfg, "boundary-unit")
    assert assigned.bucket == bucket
    assert assigned.group == expected_group
    assert assigned.model_version == expected_version


@pytest.mark.parametrize(("weight_a", "weight_b"), [(50, 50), (70, 30)])
def test_traffic_split_distribution_over_10000_units(weight_a: int, weight_b: int) -> None:
    cfg = _sample_config(
        experiment_id=f"dist-{weight_a}-{weight_b}",
        weight_a=weight_a,
        weight_b=weight_b,
    )
    count_a = sum(1 for i in range(10_000) if assign_group(cfg, f"fg-{i:05d}").group == "A")
    share_a = count_a / 10_000
    target = weight_a / 100.0
    assert abs(share_a - target) <= 0.02


def test_stage9_evaluation_draft_and_stage8_activation_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    settings = load_router_settings(root)
    draft = build_stage9_evaluation_draft(
        settings,
        production_run_id="a" * 32,
        candidate_run_id="b" * 32,
        production_sha256="c" * 64,
        candidate_sha256="d" * 64,
        training_fingerprint="e" * 64,
    )
    assert draft["holdout_opened"] is False
    assert draft["sample_size"] == 6785
    assert draft["fixed_horizon"] is True
    assert draft["early_stopping_allowed"] is False
    assert draft["assignment_unit"] == "feature_group_id"
    assert draft["observation_unit"] == "row_id"
    assert draft["primary_metric"] == "f1"
    assert draft["experiment_config"]["traffic_weight_a"] == 50
    assert draft["experiment_config"]["assignment_seed"] == 42

    db_path = tmp_path / "ab.sqlite3"
    store = ABStore(db_path)
    eval_cfg = _sample_config(
        experiment_id="eval-stage9-locked",
        experiment_type="evaluation",
        weight_a=50,
        weight_b=50,
        seed=42,
    )
    store.create_experiment(eval_cfg)

    monkeypatch.chdir(root)
    exit_code = manage_ab_main(
        [
            "--db-path",
            str(db_path),
            "activate",
            "--experiment-id",
            "eval-stage9-locked",
        ]
    )
    assert exit_code == 1
    assert store.get_experiment("eval-stage9-locked").status == "created"
    with pytest.raises(ExperimentConflictError):
        store.set_status("eval-stage9-locked", "closed")
        store.set_status("eval-stage9-locked", "active")
