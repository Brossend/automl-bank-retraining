"""Постоянное SQLite-хранилище конфигураций, назначений, предсказаний и сбоев A/B."""

from __future__ import annotations

import csv
import io
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.ab_assignment import GroupAssignment
from src.ab_config import EXPERIMENT_STATUSES, ExperimentConfig
from src.download_data import sha256, write_atomic
from src.integrity import fingerprint
from src.prepare_data import json_bytes
from src.schema import FEATURE_COLUMNS

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    experiment_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('created', 'active', 'closed')),
    model_name TEXT NOT NULL,
    production_version TEXT NOT NULL,
    candidate_version TEXT NOT NULL,
    production_run_id TEXT NOT NULL,
    candidate_run_id TEXT NOT NULL,
    production_sha256 TEXT NOT NULL,
    candidate_sha256 TEXT NOT NULL,
    data_fingerprint TEXT NOT NULL,
    training_fingerprint TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    positive_class INTEGER NOT NULL,
    threshold_a REAL NOT NULL,
    threshold_b REAL NOT NULL,
    traffic_weight_a INTEGER NOT NULL,
    traffic_weight_b INTEGER NOT NULL,
    assignment_seed INTEGER NOT NULL,
    assignment_algorithm TEXT NOT NULL,
    config_version INTEGER NOT NULL,
    config_fingerprint TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    activated_at_utc TEXT,
    closed_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS assignments (
    experiment_id TEXT NOT NULL,
    assignment_unit_id TEXT NOT NULL,
    configuration_fingerprint TEXT NOT NULL,
    assignment_bucket INTEGER NOT NULL,
    assigned_group TEXT NOT NULL CHECK (assigned_group IN ('A', 'B')),
    model_version TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (experiment_id, assignment_unit_id),
    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    row_id TEXT,
    assignment_unit_id TEXT NOT NULL,
    assignment_bucket INTEGER NOT NULL,
    assigned_group TEXT NOT NULL CHECK (assigned_group IN ('A', 'B')),
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_run_id TEXT NOT NULL,
    model_sha256 TEXT NOT NULL,
    configuration_fingerprint TEXT NOT NULL,
    input_fingerprint TEXT NOT NULL,
    prediction INTEGER NOT NULL CHECK (prediction IN (0, 1)),
    probability_yes REAL NOT NULL,
    threshold REAL NOT NULL,
    created_at_utc TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    status TEXT NOT NULL CHECK (status = 'completed'),
    UNIQUE (experiment_id, request_id),
    FOREIGN KEY (experiment_id, assignment_unit_id)
        REFERENCES assignments(experiment_id, assignment_unit_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_predictions_experiment_row_id
    ON predictions (experiment_id, row_id)
    WHERE row_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_predictions_exp_group
    ON predictions (experiment_id, assigned_group);

CREATE INDEX IF NOT EXISTS idx_predictions_exp_created
    ON predictions (experiment_id, created_at_utc);

CREATE TABLE IF NOT EXISTS request_failures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT,
    request_id TEXT,
    assignment_unit_id TEXT,
    error_code TEXT NOT NULL,
    http_status INTEGER NOT NULL,
    message TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_failures_exp_created
    ON request_failures (experiment_id, created_at_utc);
"""

CSV_COLUMNS = (
    "id",
    "experiment_id",
    "request_id",
    "row_id",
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
    "probability_yes",
    "threshold",
    "created_at_utc",
    "latency_ms",
    "status",
)


class StoreError(RuntimeError):
    """Ошибка доступности или целостности хранилища A/B."""


class ExperimentNotFoundError(LookupError):
    """Запрошенный experiment_id отсутствует в хранилище."""


class ExperimentConflictError(ValueError):
    """Конфликт состояния или конфигурации эксперимента."""


class RequestConflictError(ValueError):
    """Повторный request_id с несовместимыми данными или единицей назначения."""


@dataclass(frozen=True)
class StoredExperiment:
    config: ExperimentConfig
    status: str
    created_at_utc: str
    activated_at_utc: str | None
    closed_at_utc: str | None

    def public_document(self) -> dict[str, Any]:
        return {
            **self.config.public_document(status=self.status),
            "created_at_utc": self.created_at_utc,
            "activated_at_utc": self.activated_at_utc,
            "closed_at_utc": self.closed_at_utc,
        }


@dataclass(frozen=True)
class PredictionRecord:
    experiment_id: str
    request_id: str
    row_id: str | None
    assignment_unit_id: str
    assignment_bucket: int
    assigned_group: str
    model_name: str
    model_version: str
    model_run_id: str
    model_sha256: str
    configuration_fingerprint: str
    input_fingerprint: str
    prediction: int
    probability_yes: float
    threshold: float
    created_at_utc: str
    latency_ms: float
    status: str

    def response_payload(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "request_id": self.request_id,
            "group": self.assigned_group,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "prediction": self.prediction,
            "probability_yes": self.probability_yes,
            "threshold": self.threshold,
            "config_fingerprint": self.configuration_fingerprint,
        }


@dataclass(frozen=True)
class ClosedExperimentSnapshot:
    experiment: StoredExperiment
    predictions: tuple[PredictionRecord, ...]
    failed_requests: int


class ABStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.initialize()

    @contextmanager
    def _connect(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=10.0,
                isolation_level="IMMEDIATE" if immediate else None,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.Error as exc:
            raise StoreError(f"SQLite connection failed: {exc}") from exc
        try:
            if immediate:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if immediate and conn.in_transaction:
                conn.commit()
        except sqlite3.Error as exc:
            if conn.in_transaction:
                conn.rollback()
            raise StoreError(f"SQLite transaction failed: {exc}") from exc
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def ping(self) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT 1").fetchone()
            if row is None or row[0] != 1:
                raise StoreError("SQLite health query failed")

    @staticmethod
    def _row_to_experiment(row: sqlite3.Row) -> StoredExperiment:
        cfg = ExperimentConfig(
            experiment_id=str(row["experiment_id"]),
            experiment_type=str(row["experiment_type"]),
            model_name=str(row["model_name"]),
            production_version=str(row["production_version"]),
            candidate_version=str(row["candidate_version"]),
            production_run_id=str(row["production_run_id"]),
            candidate_run_id=str(row["candidate_run_id"]),
            production_sha256=str(row["production_sha256"]),
            candidate_sha256=str(row["candidate_sha256"]),
            data_fingerprint=str(row["data_fingerprint"]),
            training_fingerprint=str(row["training_fingerprint"]),
            schema_version=str(row["schema_version"]),
            positive_class=int(row["positive_class"]),
            threshold_a=float(row["threshold_a"]),
            threshold_b=float(row["threshold_b"]),
            traffic_weight_a=int(row["traffic_weight_a"]),
            traffic_weight_b=int(row["traffic_weight_b"]),
            assignment_seed=int(row["assignment_seed"]),
            assignment_algorithm=str(row["assignment_algorithm"]),
            config_version=int(row["config_version"]),
            config_fingerprint=str(row["config_fingerprint"]),
        )
        return StoredExperiment(
            config=cfg,
            status=str(row["status"]),
            created_at_utc=str(row["created_at_utc"]),
            activated_at_utc=str(row["activated_at_utc"]) if row["activated_at_utc"] else None,
            closed_at_utc=str(row["closed_at_utc"]) if row["closed_at_utc"] else None,
        )

    @staticmethod
    def _row_to_prediction(row: sqlite3.Row) -> PredictionRecord:
        return PredictionRecord(
            experiment_id=str(row["experiment_id"]),
            request_id=str(row["request_id"]),
            row_id=str(row["row_id"]) if row["row_id"] is not None else None,
            assignment_unit_id=str(row["assignment_unit_id"]),
            assignment_bucket=int(row["assignment_bucket"]),
            assigned_group=str(row["assigned_group"]),
            model_name=str(row["model_name"]),
            model_version=str(row["model_version"]),
            model_run_id=str(row["model_run_id"]),
            model_sha256=str(row["model_sha256"]),
            configuration_fingerprint=str(row["configuration_fingerprint"]),
            input_fingerprint=str(row["input_fingerprint"]),
            prediction=int(row["prediction"]),
            probability_yes=float(row["probability_yes"]),
            threshold=float(row["threshold"]),
            created_at_utc=str(row["created_at_utc"]),
            latency_ms=float(row["latency_ms"]),
            status=str(row["status"]),
        )

    def create_experiment(self, config: ExperimentConfig) -> tuple[StoredExperiment, bool]:
        now = datetime.now(UTC).isoformat()
        with self._connect(immediate=True) as conn:
            existing_row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (config.experiment_id,),
            ).fetchone()
            if existing_row is not None:
                existing = self._row_to_experiment(existing_row)
                if existing.config.config_fingerprint != config.config_fingerprint:
                    raise ExperimentConflictError(
                        f"Experiment {config.experiment_id!r} already exists with a different "
                        "configuration"
                    )
                return existing, True
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, experiment_type, status, model_name,
                    production_version, candidate_version, production_run_id, candidate_run_id,
                    production_sha256, candidate_sha256, data_fingerprint, training_fingerprint,
                    schema_version, positive_class, threshold_a, threshold_b,
                    traffic_weight_a, traffic_weight_b, assignment_seed, assignment_algorithm,
                    config_version, config_fingerprint, created_at_utc
                ) VALUES (
                    ?, ?, 'created', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    config.experiment_id,
                    config.experiment_type,
                    config.model_name,
                    config.production_version,
                    config.candidate_version,
                    config.production_run_id,
                    config.candidate_run_id,
                    config.production_sha256,
                    config.candidate_sha256,
                    config.data_fingerprint,
                    config.training_fingerprint,
                    config.schema_version,
                    config.positive_class,
                    config.threshold_a,
                    config.threshold_b,
                    config.traffic_weight_a,
                    config.traffic_weight_b,
                    config.assignment_seed,
                    config.assignment_algorithm,
                    config.config_version,
                    config.config_fingerprint,
                    now,
                ),
            )
            created_row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (config.experiment_id,),
            ).fetchone()
            assert created_row is not None
            return self._row_to_experiment(created_row), False

    def get_experiment(self, experiment_id: str) -> StoredExperiment:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                raise ExperimentNotFoundError(f"Unknown experiment: {experiment_id!r}")
            return self._row_to_experiment(row)

    def list_experiments(self, status: str | None = None) -> list[StoredExperiment]:
        if status is not None and status not in EXPERIMENT_STATUSES:
            raise ValueError(f"Invalid experiment status: {status!r}")
        with self._connect() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM experiments ORDER BY created_at_utc, experiment_id"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM experiments WHERE status = ? "
                    "ORDER BY created_at_utc, experiment_id",
                    (status,),
                ).fetchall()
            return [self._row_to_experiment(row) for row in rows]

    def set_status(self, experiment_id: str, target_status: str) -> tuple[StoredExperiment, bool]:
        if target_status not in ("active", "closed"):
            raise ValueError(f"Unsupported transition target: {target_status!r}")
        now = datetime.now(UTC).isoformat()
        with self._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                raise ExperimentNotFoundError(f"Unknown experiment: {experiment_id!r}")
            current = self._row_to_experiment(row)
            if current.status == target_status:
                return current, True
            if target_status == "active":
                if current.status != "created":
                    raise ExperimentConflictError(
                        f"Cannot activate experiment {experiment_id!r} "
                        f"from status {current.status!r}"
                    )
                conn.execute(
                    "UPDATE experiments SET status = 'active', activated_at_utc = ? "
                    "WHERE experiment_id = ?",
                    (now, experiment_id),
                )
            else:
                if current.status not in ("created", "active"):
                    raise ExperimentConflictError(
                        f"Cannot close experiment {experiment_id!r} from status {current.status!r}"
                    )
                conn.execute(
                    "UPDATE experiments SET status = 'closed', closed_at_utc = ? "
                    "WHERE experiment_id = ?",
                    (now, experiment_id),
                )
            updated = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            assert updated is not None
            return self._row_to_experiment(updated), False

    def lookup_prediction(
        self,
        experiment_id: str,
        request_id: str,
        assignment_unit_id: str,
        input_fingerprint: str,
        *,
        row_id: str | None = None,
    ) -> PredictionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM predictions WHERE experiment_id = ? AND request_id = ?",
                (experiment_id, request_id),
            ).fetchone()
            if row is None:
                if row_id is not None:
                    row_match = conn.execute(
                        "SELECT request_id FROM predictions WHERE experiment_id = ? AND row_id = ?",
                        (experiment_id, row_id),
                    ).fetchone()
                    if row_match is not None:
                        raise RequestConflictError(
                            f"row_id {row_id!r} already recorded under request_id "
                            f"{row_match['request_id']!r}"
                        )
                return None
            record = self._row_to_prediction(row)
            if (
                record.input_fingerprint != input_fingerprint
                or record.assignment_unit_id != assignment_unit_id
                or record.row_id != row_id
            ):
                raise RequestConflictError(
                    "request_id already used with different input features, "
                    "assignment_unit_id, or row_id"
                )
            return record

    def save_prediction(
        self,
        *,
        config: ExperimentConfig,
        request_id: str,
        row_id: str | None,
        assignment_unit_id: str,
        assignment: GroupAssignment,
        input_fingerprint: str,
        prediction: int,
        probability_yes: float,
        latency_ms: float,
    ) -> tuple[PredictionRecord, bool]:
        now = datetime.now(UTC).isoformat()
        with self._connect(immediate=True) as conn:
            exp_row = conn.execute(
                "SELECT status, config_fingerprint FROM experiments WHERE experiment_id = ?",
                (config.experiment_id,),
            ).fetchone()
            if exp_row is None:
                raise ExperimentNotFoundError(f"Unknown experiment: {config.experiment_id!r}")
            if str(exp_row["status"]) != "active":
                raise ExperimentConflictError(
                    f"Experiment {config.experiment_id!r} is {exp_row['status']}, not active"
                )
            if str(exp_row["config_fingerprint"]) != config.config_fingerprint:
                raise ExperimentConflictError("Experiment configuration fingerprint changed")

            if config.experiment_type == "evaluation" and row_id is None:
                raise ValueError("row_id is required for evaluation experiments")

            existing = conn.execute(
                "SELECT * FROM predictions WHERE experiment_id = ? AND request_id = ?",
                (config.experiment_id, request_id),
            ).fetchone()
            if existing is not None:
                record = self._row_to_prediction(existing)
                if (
                    record.input_fingerprint != input_fingerprint
                    or record.assignment_unit_id != assignment_unit_id
                    or record.row_id != row_id
                ):
                    raise RequestConflictError(
                        "request_id already used with different input features, "
                        "assignment_unit_id, or row_id"
                    )
                return record, True

            if row_id is not None:
                row_match = conn.execute(
                    "SELECT request_id FROM predictions WHERE experiment_id = ? AND row_id = ?",
                    (config.experiment_id, row_id),
                ).fetchone()
                if row_match is not None:
                    raise RequestConflictError(
                        f"row_id {row_id!r} already recorded under request_id "
                        f"{row_match['request_id']!r}"
                    )

            conn.execute(
                """
                INSERT OR IGNORE INTO assignments (
                    experiment_id, assignment_unit_id, configuration_fingerprint,
                    assignment_bucket, assigned_group, model_version, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    config.experiment_id,
                    assignment_unit_id,
                    config.config_fingerprint,
                    assignment.bucket,
                    assignment.group,
                    assignment.model_version,
                    now,
                ),
            )
            assigned_row = conn.execute(
                "SELECT * FROM assignments WHERE experiment_id = ? AND assignment_unit_id = ?",
                (config.experiment_id, assignment_unit_id),
            ).fetchone()
            assert assigned_row is not None
            if (
                str(assigned_row["assigned_group"]) != assignment.group
                or str(assigned_row["configuration_fingerprint"]) != config.config_fingerprint
            ):
                raise ExperimentConflictError(
                    "Persisted unit assignment disagrees with active experiment configuration"
                )

            conn.execute(
                """
                INSERT INTO predictions (
                    experiment_id, request_id, row_id, assignment_unit_id, assignment_bucket,
                    assigned_group, model_name, model_version, model_run_id, model_sha256,
                    configuration_fingerprint, input_fingerprint, prediction, probability_yes,
                    threshold, created_at_utc, latency_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed')
                """,
                (
                    config.experiment_id,
                    request_id,
                    row_id,
                    assignment_unit_id,
                    assignment.bucket,
                    assignment.group,
                    config.model_name,
                    assignment.model_version,
                    assignment.model_run_id,
                    assignment.model_sha256,
                    config.config_fingerprint,
                    input_fingerprint,
                    prediction,
                    probability_yes,
                    assignment.threshold,
                    now,
                    float(latency_ms),
                ),
            )
            saved = conn.execute(
                "SELECT * FROM predictions WHERE experiment_id = ? AND request_id = ?",
                (config.experiment_id, request_id),
            ).fetchone()
            assert saved is not None
            return self._row_to_prediction(saved), False

    def log_failure(
        self,
        *,
        experiment_id: str | None,
        request_id: str | None,
        assignment_unit_id: str | None,
        error_code: str,
        http_status: int,
        message: str,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO request_failures (
                    experiment_id, request_id, assignment_unit_id,
                    error_code, http_status, message, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    request_id,
                    assignment_unit_id,
                    error_code,
                    int(http_status),
                    message[:500],
                    now,
                ),
            )

    def stats(self, experiment_id: str) -> dict[str, Any]:
        experiment = self.get_experiment(experiment_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT assigned_group, model_version, status, COUNT(*) AS n
                FROM predictions
                WHERE experiment_id = ?
                GROUP BY assigned_group, model_version, status
                ORDER BY assigned_group, model_version
                """,
                (experiment_id,),
            ).fetchall()
            counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_predictions,
                    COUNT(DISTINCT request_id) AS unique_request_ids,
                    COUNT(DISTINCT assignment_unit_id) AS unique_assignment_units
                FROM predictions
                WHERE experiment_id = ?
                """,
                (experiment_id,),
            ).fetchone()
            latencies = [
                float(item[0])
                for item in conn.execute(
                    "SELECT latency_ms FROM predictions WHERE experiment_id = ? ORDER BY id",
                    (experiment_id,),
                ).fetchall()
            ]
            failure_rows = conn.execute(
                """
                SELECT error_code, http_status, COUNT(*) AS n
                FROM request_failures
                WHERE experiment_id = ?
                GROUP BY error_code, http_status
                ORDER BY http_status, error_code
                """,
                (experiment_id,),
            ).fetchall()

        total_predictions = int(counts["total_predictions"]) if counts else 0
        groups = {"A": 0, "B": 0}
        by_model_version: dict[str, int] = {}
        statuses: dict[str, int] = {}
        for row in rows:
            n = int(row["n"])
            groups[str(row["assigned_group"])] += n
            ver = str(row["model_version"])
            by_model_version[ver] = by_model_version.get(ver, 0) + n
            st = str(row["status"])
            statuses[st] = statuses.get(st, 0) + n

        total_failures = sum(int(row["n"]) for row in failure_rows)
        if total_failures:
            statuses["failed"] = total_failures

        if latencies:
            arr = np.asarray(latencies, dtype=float)
            latency_summary: dict[str, float | None] = {
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "max_ms": float(np.max(arr)),
                "mean_ms": float(np.mean(arr)),
            }
        else:
            latency_summary = {"p50_ms": None, "p95_ms": None, "max_ms": None, "mean_ms": None}

        return {
            "experiment_id": experiment_id,
            "experiment_type": experiment.config.experiment_type,
            "status": experiment.status,
            "config_fingerprint": experiment.config.config_fingerprint,
            "configured_weights": {
                "A": experiment.config.traffic_weight_a,
                "B": experiment.config.traffic_weight_b,
            },
            "model_versions": {
                "A": experiment.config.production_version,
                "B": experiment.config.candidate_version,
            },
            "total_requests": total_predictions + total_failures,
            "successful_predictions": total_predictions,
            "failed_requests": total_failures,
            "unique_request_ids": int(counts["unique_request_ids"]) if counts else 0,
            "unique_assignment_units": int(counts["unique_assignment_units"]) if counts else 0,
            "groups": groups,
            "group_shares": {
                "A": groups["A"] / total_predictions if total_predictions else None,
                "B": groups["B"] / total_predictions if total_predictions else None,
            },
            "by_model_version": by_model_version,
            "statuses": statuses,
            "failures_by_code": [
                {
                    "error_code": str(r["error_code"]),
                    "http_status": int(r["http_status"]),
                    "count": int(r["n"]),
                }
                for r in failure_rows
            ],
            "latency_ms": latency_summary,
        }

    def export_experiment(self, experiment_id: str, output_dir: Path) -> dict[str, Any]:
        experiment = self.get_experiment(experiment_id)
        summary = self.stats(experiment_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(CSV_COLUMNS)} FROM predictions "
                "WHERE experiment_id = ? ORDER BY created_at_utc, id",
                (experiment_id,),
            ).fetchall()

        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for row in rows:
            writer.writerow([row[col] for col in CSV_COLUMNS])
        csv_data = buf.getvalue().encode("utf-8")

        config_bytes = json_bytes(experiment.public_document())
        csv_path = output_dir / "prediction_log.csv"
        config_path = output_dir / "experiment_config.json"
        summary_path = output_dir / "traffic_summary.json"
        write_atomic(csv_path, csv_data)
        write_atomic(config_path, config_bytes)

        summary_with_checksums = {
            **summary,
            "exported_rows": len(rows),
            "files": {
                "experiment_config.json": sha256(config_bytes),
                "prediction_log.csv": sha256(csv_data),
            },
        }
        write_atomic(summary_path, json_bytes(summary_with_checksums))
        return summary_with_checksums

    def existing_row_ids(self, experiment_id: str) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT row_id FROM predictions WHERE experiment_id = ? AND row_id IS NOT NULL",
                (experiment_id,),
            ).fetchall()
        return {str(row["row_id"]) for row in rows}

    def closed_snapshot(self, experiment_id: str) -> ClosedExperimentSnapshot:
        """Прочитать состояние, прогнозы и сбои из одного снимка SQLite."""
        with self._connect() as conn:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)
            ).fetchone()
            if row is None:
                raise ExperimentNotFoundError(experiment_id)
            experiment = self._row_to_experiment(row)
            if experiment.status != "closed":
                raise ExperimentConflictError(
                    f"Experiment {experiment_id!r} must be closed (status={experiment.status!r})"
                )
            predictions = tuple(
                self._row_to_prediction(prediction)
                for prediction in conn.execute(
                    "SELECT * FROM predictions WHERE experiment_id = ?", (experiment_id,)
                )
            )
            failed_requests = int(
                conn.execute(
                    "SELECT COUNT(*) FROM request_failures WHERE experiment_id = ?",
                    (experiment_id,),
                ).fetchone()[0]
            )
        return ClosedExperimentSnapshot(experiment, predictions, failed_requests)

    def export_joined_inputs(
        self,
        experiment_id: str,
        features_by_row: Mapping[str, Mapping[str, object]],
        output_path: Path,
    ) -> dict[str, Any]:
        """Экспорт объединённого локального журнала входов и предсказаний без метки y."""
        self.get_experiment(experiment_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT row_id, request_id, assignment_unit_id, assigned_group, "
                "model_version, prediction, probability_yes, threshold, input_fingerprint "
                "FROM predictions WHERE experiment_id = ? ORDER BY row_id, id",
                (experiment_id,),
            ).fetchall()

        columns = (
            "row_id",
            "request_id",
            "assignment_unit_id",
            "assigned_group",
            "model_version",
            *FEATURE_COLUMNS,
            "prediction",
            "probability_yes",
            "threshold",
            "input_fingerprint",
        )
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            row_id = row["row_id"]
            if row_id is None:
                raise StoreError(f"Prediction {row['request_id']!r} has NULL row_id")
            raw_features = features_by_row.get(str(row_id))
            if raw_features is None:
                raise StoreError(f"Missing source features for row_id {row_id!r}")
            if set(raw_features.keys()) != set(FEATURE_COLUMNS):
                raise StoreError(f"Source features for row_id {row_id!r} must match 15 features")
            canonical = {name: raw_features[name] for name in FEATURE_COLUMNS}
            if fingerprint(canonical) != str(row["input_fingerprint"]):
                raise StoreError(f"input_fingerprint mismatch for row_id {row_id!r}")
            writer.writerow(
                [
                    row_id,
                    row["request_id"],
                    row["assignment_unit_id"],
                    row["assigned_group"],
                    row["model_version"],
                    *(canonical[col] for col in FEATURE_COLUMNS),
                    row["prediction"],
                    row["probability_yes"],
                    row["threshold"],
                    row["input_fingerprint"],
                ]
            )
        payload = buf.getvalue().encode("utf-8")
        write_atomic(output_path, payload)
        return {"rows": len(rows), "path": str(output_path), "sha256": sha256(payload)}
