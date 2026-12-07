"""Утверждённый протокол evaluation-эксперимента, проверка holdout и целостности A/B."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from io import BytesIO
from math import isclose
from pathlib import Path
from typing import Any

import pandas as pd
from mlflow import MlflowClient

from src.ab_assignment import assign_group
from src.ab_config import (
    ABConfigError,
    ExperimentConfig,
    build_experiment_config,
)
from src.ab_models import verify_registry_topology
from src.ab_store import (
    ABStore,
    ClosedExperimentSnapshot,
    ExperimentConflictError,
    ExperimentNotFoundError,
    PredictionRecord,
    StoredExperiment,
    StoreError,
)
from src.config import PROCESSED_DIR, SCHEMA_VERSION
from src.download_data import sha256
from src.integrity import fingerprint, read_manifest
from src.metrics import POSITIVE_CLASS
from src.registry import MODEL_NAME
from src.schema import (
    FEATURE_COLUMNS,
    LABELS,
    NUMERIC_RANGES,
    SchemaError,
    feature_group_ids,
    read_csv_frame,
    validate_values,
)

DEFAULT_PROTOCOL_REL = Path("config/ab_evaluation.json")
HEX64_PATTERN = re.compile(r"[0-9a-f]{64}")


class EvaluationError(ValueError):
    """Нарушение утверждённого протокола, целостности holdout или журнала A/B."""


@dataclass(frozen=True)
class EvaluationProtocol:
    protocol_version: int
    protocol_status: str
    experiment_id: str
    experiment_type: str
    model_name: str
    production_version: str
    candidate_version: str
    production_run_id: str
    candidate_run_id: str
    production_sha256: str
    candidate_sha256: str
    data_fingerprint: str
    training_fingerprint: str
    schema_version: str
    sample_size: int
    expected_no_count: int
    expected_yes_count: int
    ab_test_features_path: str
    ab_test_features_sha256: str
    ab_test_labels_path: str
    ab_test_labels_sha256: str
    traffic_weight_a: int
    traffic_weight_b: int
    assignment_seed: int
    assignment_algorithm: str
    assignment_unit: str
    observation_unit: str
    positive_class: int
    threshold_a: float
    threshold_b: float
    primary_metric: str
    fixed_horizon: bool
    early_stopping_allowed: bool
    alpha: float
    min_observed_f1_improvement: float
    max_observed_roc_auc_loss: float
    confidence_level: float
    bootstrap_repetitions: int
    permutation_repetitions: int
    statistical_random_seed: int
    srm_alpha: float
    required_prediction_coverage: float
    required_label_coverage: float
    statistical_algorithm_version: str
    db_path: Path
    mlflow_experiment: str
    raw_document: dict[str, Any]
    file_sha256: str
    canonical_sha256: str

    def to_experiment_config(self) -> ExperimentConfig:
        return build_experiment_config(
            experiment_id=self.experiment_id,
            experiment_type=self.experiment_type,
            model_name=self.model_name,
            production_version=self.production_version,
            candidate_version=self.candidate_version,
            production_run_id=self.production_run_id,
            candidate_run_id=self.candidate_run_id,
            production_sha256=self.production_sha256,
            candidate_sha256=self.candidate_sha256,
            data_fingerprint=self.data_fingerprint,
            training_fingerprint=self.training_fingerprint,
            schema_version=self.schema_version,
            positive_class=self.positive_class,
            threshold_a=self.threshold_a,
            threshold_b=self.threshold_b,
            traffic_weight_a=self.traffic_weight_a,
            traffic_weight_b=self.traffic_weight_b,
            assignment_seed=self.assignment_seed,
            assignment_algorithm=self.assignment_algorithm,
            config_version=self.protocol_version,
        )


def _require_hex64(value: object, label: str) -> str:
    if not isinstance(value, str) or not HEX64_PATTERN.fullmatch(value):
        raise EvaluationError(f"Invalid SHA-256 for {label}: {value!r}")
    return value


def _resolve_under(root: Path, rel: str) -> Path:
    resolved_root = root.resolve()
    candidate = Path(rel)
    resolved = (
        candidate.resolve() if candidate.is_absolute() else (resolved_root / candidate).resolve()
    )
    if not resolved.is_relative_to(resolved_root):
        raise EvaluationError(f"Configured path escapes project root: {rel}")
    return resolved


def load_evaluation_protocol(root: Path, protocol_path: Path | None = None) -> EvaluationProtocol:
    """Загрузить и строго провалидировать предфиксированный протокол этапа 9."""
    resolved_root = root.resolve()
    path = (
        protocol_path.resolve()
        if protocol_path is not None
        else (resolved_root / DEFAULT_PROTOCOL_REL).resolve()
    )
    if not path.is_file():
        raise EvaluationError(f"Evaluation protocol file not found: {path}")
    raw_bytes = path.read_bytes()
    file_digest = sha256(raw_bytes)
    try:
        doc = json.loads(raw_bytes)
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"Invalid JSON in evaluation protocol: {exc}") from exc
    if not isinstance(doc, dict):
        raise EvaluationError("Evaluation protocol must be a JSON object")

    try:
        counts = doc["expected_class_counts"]
        manifest = doc["holdout_manifest"]
        protocol = EvaluationProtocol(
            protocol_version=int(doc["protocol_version"]),
            protocol_status=str(doc["protocol_status"]),
            experiment_id=str(doc["experiment_id"]),
            experiment_type=str(doc["experiment_type"]),
            model_name=str(doc["model_name"]),
            production_version=str(doc["production_version"]),
            candidate_version=str(doc["candidate_version"]),
            production_run_id=str(doc["production_run_id"]),
            candidate_run_id=str(doc["candidate_run_id"]),
            production_sha256=_require_hex64(doc["production_sha256"], "production_sha256"),
            candidate_sha256=_require_hex64(doc["candidate_sha256"], "candidate_sha256"),
            data_fingerprint=_require_hex64(doc["data_fingerprint"], "data_fingerprint"),
            training_fingerprint=_require_hex64(
                doc["training_fingerprint"], "training_fingerprint"
            ),
            schema_version=str(doc["schema_version"]),
            sample_size=int(doc["sample_size"]),
            expected_no_count=int(counts["no"]),
            expected_yes_count=int(counts["yes"]),
            ab_test_features_path=str(manifest["ab_test_features_path"]),
            ab_test_features_sha256=_require_hex64(
                manifest["ab_test_features_sha256"], "ab_test_features_sha256"
            ),
            ab_test_labels_path=str(manifest["ab_test_labels_path"]),
            ab_test_labels_sha256=_require_hex64(
                manifest["ab_test_labels_sha256"], "ab_test_labels_sha256"
            ),
            traffic_weight_a=int(doc["traffic_weight_a"]),
            traffic_weight_b=int(doc["traffic_weight_b"]),
            assignment_seed=int(doc["assignment_seed"]),
            assignment_algorithm=str(doc["assignment_algorithm"]),
            assignment_unit=str(doc["assignment_unit"]),
            observation_unit=str(doc["observation_unit"]),
            positive_class=int(doc["positive_class"]),
            threshold_a=float(doc["threshold_a"]),
            threshold_b=float(doc["threshold_b"]),
            primary_metric=str(doc["primary_metric"]),
            fixed_horizon=bool(doc["fixed_horizon"]),
            early_stopping_allowed=bool(doc["early_stopping_allowed"]),
            alpha=float(doc["alpha"]),
            min_observed_f1_improvement=float(doc["min_observed_f1_improvement"]),
            max_observed_roc_auc_loss=float(doc["max_observed_roc_auc_loss"]),
            confidence_level=float(doc["confidence_level"]),
            bootstrap_repetitions=int(doc["bootstrap_repetitions"]),
            permutation_repetitions=int(doc["permutation_repetitions"]),
            statistical_random_seed=int(doc["statistical_random_seed"]),
            srm_alpha=float(doc["srm_alpha"]),
            required_prediction_coverage=float(doc["required_prediction_coverage"]),
            required_label_coverage=float(doc["required_label_coverage"]),
            statistical_algorithm_version=str(doc["statistical_algorithm_version"]),
            db_path=_resolve_under(resolved_root, str(doc["db_path"])),
            mlflow_experiment=str(doc["mlflow_experiment"]),
            raw_document=doc,
            file_sha256=file_digest,
            canonical_sha256=fingerprint(doc),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise EvaluationError(f"Malformed evaluation protocol fields: {exc}") from exc

    if protocol.protocol_status != "approved_pre_holdout":
        raise EvaluationError(f"Protocol status is not approved: {protocol.protocol_status!r}")
    if protocol.experiment_type != "evaluation":
        raise EvaluationError("Evaluation protocol must declare experiment_type='evaluation'")
    if protocol.model_name != MODEL_NAME or protocol.schema_version != SCHEMA_VERSION:
        raise EvaluationError("Protocol model_name or schema_version is incompatible")
    if protocol.positive_class != POSITIVE_CLASS or protocol.primary_metric.lower() != "f1":
        raise EvaluationError("Protocol must evaluate positive_class=1 and primary_metric='f1'")
    if protocol.assignment_unit != "feature_group_id" or protocol.observation_unit != "row_id":
        raise EvaluationError("Protocol assignment/observation units do not match contract")
    if not protocol.fixed_horizon or protocol.early_stopping_allowed:
        raise EvaluationError(
            "Evaluation protocol requires fixed_horizon=true without early stopping"
        )
    if protocol.expected_no_count + protocol.expected_yes_count != protocol.sample_size:
        raise EvaluationError("Expected class counts do not sum to sample_size")
    if (
        protocol.bootstrap_repetitions <= 0
        or protocol.permutation_repetitions <= 0
        or not 0 < protocol.alpha < 1
        or not 0 < protocol.confidence_level < 1
        or protocol.required_prediction_coverage != 1.0
        or protocol.required_label_coverage != 1.0
    ):
        raise EvaluationError("Invalid statistical protocol parameters")

    try:
        protocol.to_experiment_config()
    except ABConfigError as exc:
        raise EvaluationError(f"Protocol experiment config is invalid: {exc}") from exc
    return protocol


def verify_experiment_against_protocol(
    stored: StoredExperiment,
    protocol: EvaluationProtocol,
    *,
    client: MlflowClient | None = None,
) -> None:
    """Проверить точное соответствие сохранённого эксперимента протоколу и Registry."""
    expected = protocol.to_experiment_config()
    if stored.config != expected:
        raise EvaluationError(
            "Stored experiment configuration does not match pre-registered evaluation protocol"
        )
    if client is not None:
        verify_registry_topology(client, expected)


def deterministic_request_id(experiment_id: str, row_id: str) -> str:
    """Детерминированный request_id, однозначно привязанный к row_id."""
    if not experiment_id or not row_id:
        raise EvaluationError("experiment_id and row_id must be non-empty")
    raw = (experiment_id + "\0" + row_id).encode()
    return f"eval-{sha256(raw)[:24]}"


def _verify_disjoint_from_development_windows(
    root: Path,
    eval_row_ids: set[str],
    eval_group_ids: set[str],
) -> dict[str, int]:
    assignments_path = root / PROCESSED_DIR / "window_assignments.csv"
    if not assignments_path.is_file():
        raise EvaluationError(f"Missing window_assignments.csv: {assignments_path}")
    dev_rows = 0
    raw = read_csv_frame(
        assignments_path.read_bytes(),
        ("row_id", "feature_group_id", "window"),
        ",",
    )
    non_ab = raw.loc[raw["window"] != "ab_test"]
    non_ab_rows = set(non_ab["row_id"].astype(str))
    non_ab_groups = set(non_ab["feature_group_id"].astype(str))
    ab_in_manifest = raw.loc[raw["window"] == "ab_test"]
    dev_rows = len(non_ab)
    if eval_row_ids & non_ab_rows:
        raise EvaluationError("A/B holdout row_id overlaps development windows")
    if eval_group_ids & non_ab_groups:
        raise EvaluationError("A/B holdout feature_group_id overlaps development windows")
    if set(ab_in_manifest["row_id"].astype(str)) != eval_row_ids:
        raise EvaluationError("A/B holdout row_id set disagrees with window_assignments.csv")
    return {
        "development_rows": dev_rows,
        "window_assignment_ab_rows": len(ab_in_manifest),
    }


def load_and_verify_holdout_features(
    root: Path,
    protocol: EvaluationProtocol,
    *,
    features_path: Path | None = None,
    verify_manifest: bool = True,
) -> pd.DataFrame:
    """Открыть и проверить ab_test_features.csv без чтения ab_test_labels.csv."""
    resolved_root = root.resolve()
    target = (
        features_path.resolve()
        if features_path is not None
        else _resolve_under(resolved_root, protocol.ab_test_features_path)
    )
    if not target.is_file():
        raise EvaluationError(f"Holdout features CSV not found: {target}")
    raw_bytes = target.read_bytes()
    actual_sha = sha256(raw_bytes)
    if actual_sha != protocol.ab_test_features_sha256:
        raise EvaluationError(
            f"ab_test_features.csv SHA-256 mismatch: {actual_sha} != "
            f"{protocol.ab_test_features_sha256}"
        )

    dev_check: dict[str, int] = {}
    if verify_manifest:
        manifest = read_manifest(resolved_root)
        if manifest.fingerprint != protocol.data_fingerprint:
            raise EvaluationError("Split manifest data_fingerprint differs from protocol")
        manifest_sha = manifest.files.get(protocol.ab_test_features_path)
        if manifest_sha != actual_sha:
            raise EvaluationError("ab_test_features.csv SHA-256 differs from split_manifest.json")

    expected_cols = ("row_id", "feature_group_id", *FEATURE_COLUMNS)
    try:
        frame = read_csv_frame(raw_bytes, expected_cols, ",")
        if "duration" in frame.columns or "y" in frame.columns:
            raise EvaluationError("Forbidden columns duration or y found in holdout features")
        if len(frame) != protocol.sample_size:
            raise EvaluationError(
                f"Expected {protocol.sample_size} rows in holdout features, got {len(frame)}"
            )
        typed_features = validate_values(frame[list(FEATURE_COLUMNS)], NUMERIC_RANGES)
    except SchemaError as exc:
        raise EvaluationError(f"Invalid holdout features CSV: {exc}") from exc

    row_ids = frame["row_id"].astype(str)
    group_ids = frame["feature_group_id"].astype(str)
    if row_ids.nunique() != protocol.sample_size:
        raise EvaluationError("Duplicate row_id values found in holdout features")
    if group_ids.eq("").any():
        raise EvaluationError("Empty feature_group_id found in holdout features")

    canonical_groups = feature_group_ids(typed_features[list(FEATURE_COLUMNS)]).astype(str)
    if not group_ids.equals(canonical_groups):
        raise EvaluationError("feature_group_id column disagrees with canonical 15 features")

    if verify_manifest:
        dev_check = _verify_disjoint_from_development_windows(
            resolved_root,
            set(row_ids),
            set(group_ids),
        )

    result = typed_features.copy()
    result.insert(0, "feature_group_id", group_ids)
    result.insert(0, "row_id", row_ids)
    result.attrs["features_sha256"] = actual_sha
    result.attrs["dev_check"] = dev_check
    return result


def load_and_verify_holdout_labels(
    root: Path,
    protocol: EvaluationProtocol,
    expected_row_ids: set[str],
    *,
    labels_path: Path | None = None,
    verify_manifest: bool = True,
) -> pd.DataFrame:
    """Открыть ab_test_labels.csv ПОСЛЕ закрытия эксперимента и проверить 1-to-1 целостность."""
    resolved_root = root.resolve()
    target = (
        labels_path.resolve()
        if labels_path is not None
        else _resolve_under(resolved_root, protocol.ab_test_labels_path)
    )
    if not target.is_file():
        raise EvaluationError(f"Holdout labels CSV not found: {target}")
    raw_bytes = target.read_bytes()
    actual_sha = sha256(raw_bytes)
    if actual_sha != protocol.ab_test_labels_sha256:
        raise EvaluationError(
            f"ab_test_labels.csv SHA-256 mismatch: {actual_sha} != {protocol.ab_test_labels_sha256}"
        )

    if verify_manifest:
        manifest = read_manifest(resolved_root)
        manifest_sha = manifest.files.get(protocol.ab_test_labels_path)
        if manifest_sha != actual_sha:
            raise EvaluationError("ab_test_labels.csv SHA-256 differs from split_manifest.json")

    try:
        frame = read_csv_frame(raw_bytes, ("row_id", "y"), ",")
    except SchemaError as exc:
        raise EvaluationError(f"Invalid holdout labels CSV: {exc}") from exc

    if len(frame) != protocol.sample_size:
        raise EvaluationError(
            f"Expected {protocol.sample_size} rows in holdout labels, got {len(frame)}"
        )
    row_ids = frame["row_id"].astype(str)
    if row_ids.nunique() != protocol.sample_size:
        raise EvaluationError("Duplicate row_id values found in holdout labels")
    if set(row_ids) != expected_row_ids:
        raise EvaluationError("Holdout label row_ids do not match expected experiment row_ids")

    raw_y = frame["y"].astype(str)
    if set(raw_y).issubset({"no", "yes"}):
        y_values = raw_y.map(LABELS).astype("int64")
    elif set(raw_y).issubset({"0", "1"}):
        y_values = raw_y.astype("int64")
    else:
        raise EvaluationError(f"Invalid target labels in holdout labels CSV: {set(raw_y)}")

    n_yes = int((y_values == 1).sum())
    n_no = int((y_values == 0).sum())
    if n_yes != protocol.expected_yes_count or n_no != protocol.expected_no_count:
        raise EvaluationError(
            f"Label class counts ({n_no} no, {n_yes} yes) disagree with protocol "
            f"({protocol.expected_no_count} no, {protocol.expected_yes_count} yes)"
        )

    out = pd.DataFrame({"row_id": row_ids, "y": y_values})
    out.attrs["labels_sha256"] = actual_sha
    return out


def features_map_from_frame(features_df: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Преобразовать DataFrame признаков holdout в словарь row_id -> канонические 15 фич."""
    mapping: dict[str, dict[str, object]] = {}
    for row in features_df.to_dict(orient="records"):
        row_id = str(row["row_id"])
        canonical: dict[str, object] = {
            name: (int(row[name]) if name in NUMERIC_RANGES else str(row[name]))
            for name in FEATURE_COLUMNS
        }
        mapping[row_id] = canonical
    return mapping


JOURNAL_EXACT_FIELDS = (
    "experiment_id",
    "row_id",
    "request_id",
    "assignment_unit_id",
    "assignment_bucket",
    "assigned_group",
    "model_name",
    "model_version",
    "model_run_id",
    "model_sha256",
    "configuration_fingerprint",
    "input_fingerprint",
    "prediction",
    "status",
)
JOURNAL_FLOAT_FIELDS = ("probability_yes", "threshold")
JOURNAL_FLOAT_ATOL = 1e-12


def _check_logged_prediction(exported: dict[str, Any], original: PredictionRecord) -> None:
    for field in JOURNAL_EXACT_FIELDS:
        if exported[field] != str(getattr(original, field)):
            raise EvaluationError(f"SQLite prediction mismatch for {original.row_id!r}: {field}")
    for field in JOURNAL_FLOAT_FIELDS:
        try:
            value = float(exported[field])
        except (TypeError, ValueError) as exc:
            raise EvaluationError(f"Invalid number in prediction_log.csv: {field}") from exc
        if not isclose(value, getattr(original, field), rel_tol=0.0, abs_tol=JOURNAL_FLOAT_ATOL):
            raise EvaluationError(f"SQLite prediction mismatch for {original.row_id!r}: {field}")


def read_closed_snapshot(store: ABStore, protocol: EvaluationProtocol) -> ClosedExperimentSnapshot:
    try:
        snapshot = store.closed_snapshot(protocol.experiment_id)
    except (ExperimentConflictError, ExperimentNotFoundError, StoreError) as exc:
        raise EvaluationError(f"Cannot read closed SQLite experiment: {exc}") from exc
    verify_experiment_against_protocol(snapshot.experiment, protocol)
    return snapshot


def verify_closed_journal_and_join(
    *,
    snapshot: ClosedExperimentSnapshot,
    protocol: EvaluationProtocol,
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    prediction_log_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Проверить закрытый журнал предсказаний и объединить 1-to-1 с признаками и метками."""
    stored = snapshot.experiment

    if not prediction_log_path.is_file():
        raise EvaluationError(f"Exported prediction_log.csv not found: {prediction_log_path}")
    log_bytes = prediction_log_path.read_bytes()
    log_sha256 = sha256(log_bytes)
    pred_df = pd.read_csv(BytesIO(log_bytes), dtype=str, keep_default_na=False)
    if not set((*JOURNAL_EXACT_FIELDS, *JOURNAL_FLOAT_FIELDS)).issubset(pred_df.columns):
        raise EvaluationError("prediction_log.csv is missing required prediction fields")
    if len(pred_df) != protocol.sample_size:
        raise EvaluationError(
            f"Expected {protocol.sample_size} predictions in closed journal, got {len(pred_df)}"
        )

    feature_rows = features_map_from_frame(features_df)
    expected_groups = {
        str(r["row_id"]): str(r["feature_group_id"])
        for r in features_df[["row_id", "feature_group_id"]].to_dict(orient="records")
    }
    config = stored.config
    originals = {row.row_id: row for row in snapshot.predictions}
    if (
        None in originals
        or len(originals) != len(snapshot.predictions)
        or set(originals) != set(pred_df["row_id"])
    ):
        raise EvaluationError("prediction_log.csv row_ids disagree with SQLite predictions")

    seen_rows: set[str] = set()
    group_by_unit: dict[str, str] = {}
    parsed_records: list[dict[str, Any]] = []

    for rec in pred_df.to_dict(orient="records"):
        row_id = str(rec["row_id"])
        unit_id = str(rec["assignment_unit_id"])
        req_id = str(rec["request_id"])
        if row_id in seen_rows or row_id not in feature_rows:
            raise EvaluationError(f"Duplicate or extraneous row_id in prediction log: {row_id!r}")
        seen_rows.add(row_id)
        original = originals[row_id]
        _check_logged_prediction(rec, original)

        if expected_groups[row_id] != unit_id:
            raise EvaluationError(f"assignment_unit_id mismatch for row_id {row_id!r}")
        if req_id != deterministic_request_id(config.experiment_id, row_id):
            raise EvaluationError(f"Non-deterministic request_id for row_id {row_id!r}")

        expected_assign = assign_group(config, unit_id)
        if int(rec["assignment_bucket"]) != expected_assign.bucket:
            raise EvaluationError(f"assignment_bucket mismatch for row_id {row_id!r}")
        if str(rec["assigned_group"]) != expected_assign.group:
            raise EvaluationError(f"assigned_group mismatch for row_id {row_id!r}")
        if unit_id in group_by_unit and group_by_unit[unit_id] != expected_assign.group:
            raise EvaluationError(f"Assignment unit {unit_id!r} appears in both groups")
        group_by_unit[unit_id] = expected_assign.group

        if (
            str(rec["model_version"]) != expected_assign.model_version
            or str(rec["model_run_id"]) != expected_assign.model_run_id
            or str(rec["model_sha256"]) != expected_assign.model_sha256
            or str(rec["configuration_fingerprint"]) != config.config_fingerprint
            or str(rec["status"]) != "completed"
        ):
            raise EvaluationError(f"Model/config provenance mismatch for row_id {row_id!r}")

        expected_input_fp = fingerprint(feature_rows[row_id])
        if str(rec["input_fingerprint"]) != expected_input_fp:
            raise EvaluationError(f"input_fingerprint mismatch for row_id {row_id!r}")

        prob = float(rec["probability_yes"])
        pred = int(rec["prediction"])
        threshold = float(rec["threshold"])
        if (
            not isclose(
                threshold, expected_assign.threshold, rel_tol=0.0, abs_tol=JOURNAL_FLOAT_ATOL
            )
            or not 0.0 <= prob <= 1.0
            or not 0.0 <= original.probability_yes <= 1.0
        ):
            raise EvaluationError(f"Invalid probability or threshold for row_id {row_id!r}")
        expected_pred = 1 if prob >= threshold else 0
        if pred != expected_pred:
            raise EvaluationError(
                f"prediction {pred} disagrees with probability {prob} >= {threshold}"
            )

        parsed_records.append(
            {
                "row_id": row_id,
                "request_id": req_id,
                "assignment_unit_id": unit_id,
                "assignment_bucket": expected_assign.bucket,
                "assigned_group": expected_assign.group,
                "model_version": expected_assign.model_version,
                "model_run_id": expected_assign.model_run_id,
                "model_sha256": expected_assign.model_sha256,
                "configuration_fingerprint": config.config_fingerprint,
                "input_fingerprint": expected_input_fp,
                "prediction": pred,
                "probability_yes": original.probability_yes,
                "threshold": original.threshold,
                "latency_ms": original.latency_ms,
            }
        )

    if seen_rows != set(feature_rows.keys()):
        raise EvaluationError("Closed journal row_id set does not match holdout features")

    if snapshot.failed_requests != 0:
        raise EvaluationError(
            f"Evaluation journal contains unresolved/recorded failures: {snapshot.failed_requests}"
        )

    parsed_df = pd.DataFrame(parsed_records)
    merged = features_df.merge(parsed_df, on="row_id", how="inner", validate="one_to_one").merge(
        labels_df, on="row_id", how="inner", validate="one_to_one"
    )
    if len(merged) != protocol.sample_size:
        raise EvaluationError("One-to-one merge across features, predictions, and labels failed")

    integrity = {
        "experiment_id": protocol.experiment_id,
        "status": stored.status,
        "sample_size": protocol.sample_size,
        "unique_row_ids": len(merged),
        "prediction_coverage": len(parsed_df) / protocol.sample_size,
        "label_coverage": len(labels_df) / protocol.sample_size,
        "unresolved_failures": snapshot.failed_requests,
        "sqlite_predictions_verified": len(originals),
        "prediction_log_sha256": log_sha256,
        "features_sha256": features_df.attrs.get(
            "features_sha256", protocol.ab_test_features_sha256
        ),
        "labels_sha256": labels_df.attrs.get("labels_sha256", protocol.ab_test_labels_sha256),
        "all_checks_passed": True,
    }
    return merged, integrity
