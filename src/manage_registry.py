"""Команды чтения MLflow Registry и регистрации проверенного кандидата."""

import argparse
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow
from mlflow import MlflowClient

from src.download_data import write_atomic
from src.inference import LOCAL_TRACKING_URI
from src.integrity import read_manifest
from src.prepare_data import json_bytes
from src.registry import MODEL_NAME, RegistryError, registry_lock, registry_lock_path
from src.registry_lifecycle import assert_no_pending_lifecycle
from src.registry_receipt import (
    THRESHOLDS,
    AdmissionRejected,
    load_object,
    read_receipt,
    review_candidate,
)
from src.registry_registration import checked_state, register_reviewed, state, verify_version

REPORT_DIR = Path("reports/registry")
LOGGER = logging.getLogger(__name__)


def save_report(root: Path, name: str, payload: dict[str, Any]) -> None:
    write_atomic(root / REPORT_DIR / name, json_bytes(payload))


def register(root: Path, client: MlflowClient, retraining_id: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "operation_id": uuid4().hex,
        "retraining_id": retraining_id,
        "status": "running",
        "model_name": MODEL_NAME,
    }
    with registry_lock(registry_lock_path(root)):
        save_report(root, "registration_result.json", result)
        try:
            assert_no_pending_lifecycle(root)
            config = load_object(root / "config/registry.json")
            timeout = config["ready_timeout_seconds"]
            if (
                config["model_name"] != MODEL_NAME
                or type(timeout) is not int
                or timeout <= 0
                or config["prediction_threshold"] != THRESHOLDS["prediction"]
                or any(
                    config[key] != THRESHOLDS[key] for key in ("max_roc_auc_loss", "min_f1_delta")
                )
            ):
                raise RegistryError("Incompatible Registry configuration")
            manifest = read_manifest(root)
            result["before"] = state(client)
            receipt = read_receipt(root, retraining_id, manifest)
            reviewed = review_candidate(root, client, manifest, receipt)
            registered, reused = register_reviewed(client, manifest, reviewed, timeout)
            result.update(registered)
            result["after"] = result.pop("state")
            result["status"] = "reused" if reused else "completed"
            save_report(root, "registry_state.json", result["after"])
            save_report(root, "candidate_version.json", result["candidate"])
            save_report(root, "model_load_checks.json", result["verification"])
        except AdmissionRejected as exc:
            result.update(status="rejected", reason=str(exc))
        except Exception as exc:
            LOGGER.exception("Candidate registration failed")
            result.update(status="failed", reason=str(exc))
        save_report(root, f"registration/{result['operation_id']}.json", result)
        save_report(root, "registration_result.json", result)
    return result


def review_only(root: Path, client: MlflowClient, retraining_id: str) -> dict[str, Any]:
    try:
        assert_no_pending_lifecycle(root)
        manifest = read_manifest(root)
        receipt = read_receipt(root, retraining_id, manifest)
        reviewed = review_candidate(root, client, manifest, receipt)
        return {
            "status": "completed",
            "retraining_id": retraining_id,
            "attempt_id": receipt.attempt_id,
            "check_id": receipt.check_id,
            "eligible_for_staging": True,
            "baseline_version": receipt.baseline["version"],
            "baseline_run_id": receipt.baseline["run_id"],
            "candidate_run_id": receipt.run_id,
            "serving_uri": receipt.serving_uri,
            "model_sha256": receipt.serving_sha,
            "validation": {
                "A": reviewed.evaluation.baseline.document(),
                "B": reviewed.evaluation.candidate.document(),
            },
        }
    except AdmissionRejected as exc:
        return {"status": "rejected", "retraining_id": retraining_id, "reason": str(exc)}
    except Exception as exc:
        LOGGER.exception("Candidate review failed")
        return {"status": "failed", "retraining_id": retraining_id, "reason": str(exc)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    commands.add_parser("status")
    commands.add_parser("verify").add_argument("--version", required=True)
    commands.add_parser("review-candidate").add_argument("--retraining-id", required=True)
    commands.add_parser("register-candidate").add_argument("--retraining-id", required=True)
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    root = arguments.project_root.resolve()
    tracking_uri = arguments.tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    try:
        client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
        if arguments.command == "register-candidate":
            result = register(root, client, arguments.retraining_id)
        elif arguments.command == "review-candidate":
            result = review_only(root, client, arguments.retraining_id)
        elif arguments.command == "list":
            result = {"status": "completed", **state(client)}
        else:
            manifest = read_manifest(root)
            if arguments.command == "status":
                verified = checked_state(client, manifest)
                save_report(root, "registry_state.json", verified)
                result = {"status": "completed", **verified}
            else:
                verified = verify_version(client, manifest, arguments.version)
                result = {"status": "completed", "verified": verified}
    except Exception as exc:
        LOGGER.exception("Registry command failed")
        result = {"status": "failed", "reason": str(exc)}
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
