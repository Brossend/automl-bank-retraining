"""Внутренние операции выпуска с проверяемым решением и журналом восстановления."""

import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from mlflow import MlflowClient

from src.download_data import write_atomic
from src.prepare_data import json_bytes
from src.registry import (
    ALIAS,
    ARCHIVED,
    CHALLENGER,
    MODEL_NAME,
    PRODUCTION,
    STAGING,
    RegistryError,
    aliases_for,
    model_uri,
    registry_lock,
    registry_lock_path,
    resolve_production,
    validate_model_version,
    validate_signature,
    versions_for,
)
from src.registry_receipt import load_object

JOURNAL_DIR = Path("reports/registry/lifecycle")


@dataclass(frozen=True)
class ReleaseBinding:
    production_version: str
    candidate_version: str
    production_sha256: str
    candidate_sha256: str
    data_fingerprint: str
    training_fingerprint: str
    experiment_data_sha256: str
    experiment_config_sha256: str


class ReleaseVerifier(Protocol):
    def verify(self, decision_id: str, binding: ReleaseBinding) -> None:
        """Check independent evidence, current experiment inputs and release verdict, or raise."""


@dataclass(frozen=True)
class Change:
    kind: str
    target: str
    value: str


def topology(client: MlflowClient) -> dict[str, dict[str, str]]:
    return {
        "stage": {str(model.version): model.current_stage for model in versions_for(client)},
        "alias": aliases_for(client),
    }


def checkpoints(
    before: dict[str, dict[str, str]],
    changes: list[Change],
) -> list[dict[str, dict[str, str]]]:
    snapshots = [before]
    for change in changes:
        next_state = {key: dict(values) for key, values in snapshots[-1].items()}
        if change.value:
            next_state[change.kind][change.target] = change.value
        else:
            del next_state[change.kind][change.target]
        snapshots.append(next_state)
    return snapshots


class RegistryLifecycle:
    def __init__(
        self,
        root: Path,
        client: MlflowClient,
        data_fingerprint: str,
        verifier: ReleaseVerifier | None = None,
    ) -> None:
        self.root = root
        self.client = client
        self.data_fingerprint = data_fingerprint
        self.verifier = verifier

    def promote(
        self, operation_id: str, decision_id: str, binding: ReleaseBinding
    ) -> dict[str, Any]:
        if self.verifier is None or not decision_id.strip():
            raise RegistryError("Promotion requires a verified independent A/B decision")
        return self._operate(
            operation_id,
            {
                "kind": "promotion",
                "decision_id": decision_id,
                "binding": asdict(binding),
                "current": binding.production_version,
                "target": binding.candidate_version,
            },
        )

    def reject(self, operation_id: str, candidate_version: str, reason: str) -> dict[str, Any]:
        return self._operate(
            operation_id,
            {
                "kind": "rejection",
                "target": candidate_version,
                "reason": self._reason(reason),
            },
        )

    def rollback(
        self,
        operation_id: str,
        current_version: str,
        promotion_id: str,
        reason: str,
    ) -> dict[str, Any]:
        return self._operate(
            operation_id,
            {
                "kind": "rollback",
                "current": current_version,
                "promotion_id": promotion_id,
                "reason": self._reason(reason),
            },
        )

    @staticmethod
    def _reason(reason: str) -> str:
        if not reason.strip():
            raise RegistryError("A reason is required")
        return reason.strip()

    def _path(self, operation_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", operation_id):
            raise RegistryError("Invalid lifecycle operation ID")
        return self.root / JOURNAL_DIR / f"{operation_id}.json"

    def _save(self, path: Path, journal: dict[str, Any]) -> None:
        journal["updated_at"] = datetime.now(UTC).isoformat()
        write_atomic(path, json_bytes(journal))

    def _artifacts(self, versions: tuple[str, str]) -> dict[str, str]:
        if versions[0] == versions[1] or not all(n.isdecimal() for n in versions):
            raise RegistryError("Lifecycle requires two different numeric versions")
        hashes = {}
        for number in versions:
            model = self.client.get_model_version(MODEL_NAME, number)
            hashes[number] = validate_model_version(self.client, model, self.data_fingerprint)
            validate_signature(model_uri(number))
        return hashes

    def _verify_release(self, request: dict[str, Any], hashes: dict[str, str]) -> None:
        binding = ReleaseBinding(**request["binding"])
        candidate = self.client.get_model_version(MODEL_NAME, binding.candidate_version)
        if (
            self.verifier is None
            or binding.data_fingerprint != self.data_fingerprint
            or binding.production_sha256 != hashes[binding.production_version]
            or binding.candidate_sha256 != hashes[binding.candidate_version]
            or binding.training_fingerprint != candidate.tags.get("training_fingerprint")
            or candidate.tags.get("eligible_for_staging") != "true"
            or candidate.tags.get("baseline_version") != binding.production_version
            or candidate.tags.get("baseline_run_id")
            != self.client.get_model_version(MODEL_NAME, binding.production_version).run_id
            or not all(
                re.fullmatch(r"[0-9a-f]{64}", digest)
                for digest in (
                    binding.training_fingerprint,
                    binding.experiment_data_sha256,
                    binding.experiment_config_sha256,
                )
            )
        ):
            raise RegistryError("A/B decision does not bind the eligible versions and artifacts")
        self.verifier.verify(request["decision_id"], binding)

    def _plan(self, request: dict[str, Any], before: dict[str, dict[str, str]]) -> dict[str, Any]:
        current = str(resolve_production(self.client).version)
        kind = request["kind"]
        if kind != "rejection" and current != request["current"]:
            raise RegistryError("Expected Production version is stale")
        if kind == "rollback":
            promotion = load_object(self._path(request["promotion_id"]))
            if (
                promotion["status"] != "completed"
                or promotion["request"]["kind"] != "promotion"
                or promotion["request"]["target"] != current
            ):
                raise RegistryError(
                    "Rollback requires a completed promotion for current Production"
                )
            target = promotion["request"]["current"]
            if before["stage"].get(target) != ARCHIVED:
                raise RegistryError("Previous Production must be Archived")
        else:
            target = request["target"]
            if before["stage"].get(target) != STAGING:
                raise RegistryError("Candidate must be in Staging")

        hashes = self._artifacts((current, target))
        challenger = before["alias"].get(CHALLENGER)
        if kind == "promotion":
            if challenger != target or list(before["stage"].values()).count(STAGING) != 1:
                raise RegistryError("Expected a single Staging candidate matching challenger")
            self._verify_release(request, hashes)
        if kind == "rollback" and hashes != promotion["hashes"]:
            raise RegistryError("Rollback artifacts differ from completed promotion")

        changes = [Change("stage", target, ARCHIVED)]
        if kind != "rejection":
            changes = [
                Change("stage", target, PRODUCTION),
                Change("stage", current, ARCHIVED),
                Change("alias", ALIAS, target),
            ]
        if challenger == target and kind != "rollback":
            changes.append(Change("alias", CHALLENGER, ""))
        return {
            "status": "running",
            "request": request,
            "before": before,
            "versions": [current, target],
            "hashes": hashes,
            "changes": [asdict(change) for change in changes],
            "applied": 0,
            "pending": False,
            "created_at": datetime.now(UTC).isoformat(),
        }

    def _apply(self, change: Change) -> None:
        if change.kind == "stage":
            self.client.transition_model_version_stage(MODEL_NAME, change.target, change.value)
        elif change.value:
            self.client.set_registered_model_alias(MODEL_NAME, change.target, change.value)
        else:
            self.client.delete_registered_model_alias(MODEL_NAME, change.target)

    def _operate(self, operation_id: str, request: dict[str, Any]) -> dict[str, Any]:
        path = self._path(operation_id)
        with registry_lock(registry_lock_path(self.root)):
            if path.exists():
                journal = load_object(path)
                if journal["request"] != request:
                    raise RegistryError("Lifecycle operation ID was used with another request")
                if journal["status"] == "completed":
                    return {**journal, "reused": True}
            else:
                journal = None
            assert_no_pending_lifecycle(self.root, allowed=path)
            if journal is None:
                journal = self._plan(request, topology(self.client))
                journal["operation_id"] = operation_id
                self._save(path, journal)
            else:
                current, target = journal["versions"]
                hashes = self._artifacts((current, target))
                if hashes != journal["hashes"]:
                    raise RegistryError("Lifecycle artifacts changed during recovery")
                if request["kind"] == "promotion":
                    self._verify_release(request, hashes)

            changes = [Change(**change) for change in journal["changes"]]
            snapshots = checkpoints(journal["before"], changes)
            try:
                for index in range(journal["applied"], len(changes)):
                    actual = topology(self.client)
                    if journal["pending"] and actual == snapshots[index + 1]:
                        pass  # API applied the operation before losing its response.
                    elif actual == snapshots[index]:
                        journal["pending"] = True
                        self._save(path, journal)
                        self._apply(changes[index])
                    else:
                        raise RegistryError("Registry diverged from the lifecycle journal")
                    if topology(self.client) != snapshots[index + 1]:
                        raise RegistryError("Registry did not reach the expected checkpoint")
                    journal.update(applied=index + 1, pending=False)
                    journal.pop("failure", None)
                    self._save(path, journal)
                if topology(self.client) != snapshots[-1]:
                    raise RegistryError("Registry diverged before lifecycle completion")
                resolve_production(self.client)
                journal.update(status="completed", after=snapshots[-1])
                self._save(path, journal)
            except Exception as exc:
                journal["failure"] = str(exc)
                self._save(path, journal)
                raise
            return journal


def assert_no_pending_lifecycle(root: Path, allowed: Path | None = None) -> None:
    for path in (root / JOURNAL_DIR).glob("*.json"):
        if path != allowed and load_object(path)["status"] != "completed":
            raise RegistryError(f"Unfinished lifecycle operation: {path.stem}")
