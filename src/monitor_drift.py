"""CLI построения эталона, отбора сценариев и проверки Data Drift."""

import argparse
import json
import logging
import os
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import mlflow
import numpy as np
import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits

from src.data import load_development_window
from src.download_data import write_atomic
from src.drift import FeaturePSI
from src.drift_config import DRIFT_FIGURES, DRIFT_REPORTS, SCENARIOS, DriftConfig, read_drift_config
from src.drift_decision import decision_state, make_decision
from src.drift_figures import distribution_figure, psi_figure
from src.drift_reference import (
    PROFILE_PATH,
    ReferenceProfile,
    build_profile,
    compare_window,
    load_profile,
)
from src.drift_scenarios import (
    category_quotas,
    load_current,
    reference_shares,
    sample_groups,
    save_scenarios,
)
from src.inference import LOCAL_TRACKING_URI
from src.integrity import DataManifest, IntegrityError, read_manifest
from src.prepare_data import csv_bytes, json_bytes

LOGGER = logging.getLogger(__name__)
EXPERIMENT = "bank-marketing-drift"
COMPARISON_FIGURES = ("psi_comparison.png", "contact_distribution.png", "top_shifted.png")


@dataclass(frozen=True)
class Check:
    scenario: str
    summary: dict[str, object]
    features: list[FeaturePSI]
    class_diagnostics: dict[str, object] | None
    seconds: float


def read_inputs(root: Path) -> tuple[DriftConfig, DataManifest]:
    config = read_drift_config(root)
    manifest = read_manifest(root)
    if manifest.fingerprint != config.dataset_fingerprint:
        raise IntegrityError("Experimental dataset fingerprint differs from config/drift.json")
    return config, manifest


def create_profile(
    root: Path, reference: pd.DataFrame, config: DriftConfig, manifest: DataManifest
) -> ReferenceProfile:
    profile = build_profile(reference.loc[:, list(config.monitored_features)], config, manifest)
    write_atomic(root / PROFILE_PATH, json_bytes(profile.document()))
    return profile


def check_window(
    root: Path,
    name: str,
    config: DriftConfig,
    manifest: DataManifest,
    profile: ReferenceProfile,
    external: Path | None = None,
) -> Check:
    start = time.perf_counter()
    window = load_current(root, name, config, manifest, external)
    features = compare_window(profile, window.features, config)
    summary = make_decision(name, profile, window, config, features)
    diagnostics = None
    if window.diagnostics is not None:
        reference = manifest.counts["reference"]
        current = window.diagnostics
        reference_share = reference["yes"] / reference["rows"]
        current_share = current["yes"] / current["rows"]
        diagnostics = {
            "reference": reference,
            "current": current,
            "reference_yes_share": reference_share,
            "current_yes_share": current_share,
            "delta_yes_share": current_share - reference_share,
        }
    return Check(name, summary, features, diagnostics, time.perf_counter() - start)


def write_results(root: Path, check: Check, config: DriftConfig) -> None:
    output = root / DRIFT_REPORTS / check.scenario
    write_atomic(
        output / "report.json",
        json_bytes(
            {
                **check.summary,
                "psi_config": config.psi_settings(),
                "features": [asdict(result) for result in check.features],
                "class_diagnostics": check.class_diagnostics,
            }
        ),
    )
    table = pd.DataFrame(
        {
            "feature": item.feature,
            "kind": item.kind,
            "psi": item.psi,
            "severity": item.severity,
            "exceeds_threshold": item.exceeds_threshold,
        }
        for item in check.features
    )
    detail = pd.DataFrame(
        {"feature": item.feature, "kind": item.kind, **asdict(bucket)}
        for item in check.features
        for bucket in item.buckets
    )
    write_atomic(output / "psi.csv", csv_bytes(table))
    write_atomic(output / "buckets.csv", csv_bytes(detail))
    write_atomic(
        root / DRIFT_FIGURES / f"psi_{check.scenario}.png",
        psi_figure({check.scenario: check.features}, config.psi_threshold),
    )


def diagnostic(
    reference: pd.DataFrame, pool: pd.DataFrame, profile: ReferenceProfile, config: DriftConfig
) -> dict[str, object]:
    quotas = category_quotas(reference_shares(reference), config.scenario_size)
    samples = []
    count = 0
    for seed in config.diagnostic_seeds:
        frame = sample_groups(pool, quotas, np.random.default_rng(seed))
        features = compare_window(profile, frame.loc[:, list(config.monitored_features)], config)
        triggered = [item.feature for item in features if item.exceeds_threshold]
        count += bool(triggered)
        samples.append(
            {
                "seed": seed,
                "size": len(frame),
                "features": {item.feature: item.psi for item in features},
                "max_psi": max(item.psi for item in features),
                "triggered_features": triggered,
            }
        )
    return {
        "design": "Independent seeds, each drawing contact-matched groups from the full pool",
        "reference_fingerprint": profile.id,
        "seeds": config.diagnostic_seeds,
        "windows": len(samples),
        "triggered_windows": count,
        "samples": samples,
    }


def write_comparison(root: Path, checks: list[Check], config: DriftConfig) -> None:
    windows = {check.scenario: check.features for check in checks}
    shifted = sorted(windows["contact_drift"], key=lambda result: result.psi, reverse=True)[:4]
    figures = (
        psi_figure(windows, config.psi_threshold),
        distribution_figure(windows, ["contact"]),
        distribution_figure(windows, [item.feature for item in shifted]),
    )
    for name, content in zip(COMPARISON_FIGURES, figures, strict=True):
        write_atomic(root / DRIFT_FIGURES / name, content)


def track(
    root: Path, uri: str, check: Check, check_id: str, config: DriftConfig, comparison: bool
) -> None:
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.set_experiment(EXPERIMENT)
    output = root / DRIFT_REPORTS / check.scenario
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=check.scenario) as run:
        mlflow.log_params(
            {
                **{
                    key: value
                    for key, value in check.summary.items()
                    if key not in ("max_psi", "drifted_features_count", "retraining_required")
                },
                **config.psi_settings(),
                "check_id": check_id,
            }
        )
        mlflow.log_metrics(
            {
                **{f"psi_{item.feature}": item.psi for item in check.features},
                "max_psi": max(result.psi for result in check.features),
                "drifted_features_count": sum(item.exceeds_threshold for item in check.features),
                "retraining_required": int(bool(check.summary["retraining_required"])),
                "check_seconds": check.seconds,
            }
        )
        for name in ("report.json", "psi.csv", "buckets.csv"):
            mlflow.log_artifact(str(output / name), "evaluation")
        mlflow.log_artifact(str(root / PROFILE_PATH), "reference")
        mlflow.log_artifact(str(root / DRIFT_FIGURES / f"psi_{check.scenario}.png"), "figures")
        if comparison:
            mlflow.log_artifact(str(root / DRIFT_REPORTS / "diagnostics.json"), "evaluation")
            for name in COMPARISON_FIGURES:
                mlflow.log_artifact(str(root / DRIFT_FIGURES / name), "figures")
    tracking = {
        "experiment_id": experiment.experiment_id,
        "run_id": run.info.run_id,
        "tracking_uri": uri,
        "scenario": check.scenario,
        "check_id": check_id,
    }
    write_atomic(output / "tracking.json", json_bytes(tracking))
    LOGGER.info(
        "MLflow experiment=%s run=%s scenario=%s",
        experiment.experiment_id,
        run.info.run_id,
        check.scenario,
    )


def publish_decision(
    root: Path,
    scenario: str,
    check_id: str,
    summary: dict[str, object],
    extra_path: Path | None = None,
) -> None:
    payload = json_bytes({"check_id": check_id, **summary})
    path = root / DRIFT_REPORTS / scenario / "decision.json"
    write_atomic(path, payload)
    if extra_path is not None:
        resolved = (
            (root / extra_path).resolve() if not extra_path.is_absolute() else extra_path.resolve()
        )
        if not resolved.is_relative_to(root.resolve()):
            raise ValueError("Decision output path escapes project root")
        write_atomic(resolved, payload)


def execute(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    names = (
        SCENARIOS if args.command == "run" else (args.scenario,) if args.command == "check" else ()
    )
    check_id = args.check_id or uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", check_id) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name) for name in names
    ):
        raise ValueError("Invalid scenario name or check ID")
    lock = root / ".runtime/drift.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    decision_out = getattr(args, "decision_out", None)
    with FileLock(str(lock), timeout=30), threadpool_limits(limits=1):
        for name in names:
            publish_decision(
                root, name, check_id, decision_state(name, "running", "check_started"), decision_out
            )
        try:
            run_commands(root, args, names, check_id)
        except Exception as exc:
            for name in names:
                publish_decision(
                    root, name, check_id, decision_state(name, "error", str(exc)), decision_out
                )
            raise


def run_commands(
    root: Path, args: argparse.Namespace, names: tuple[str, ...], check_id: str
) -> None:
    config, manifest = read_inputs(root)
    if args.command == "check":
        profile = load_profile(root, config, manifest)
        checks = [check_window(root, args.scenario, config, manifest, profile, args.current)]
    else:
        reference = load_development_window(root, "reference", manifest=manifest)
        if args.command in ("profile", "run"):
            profile = create_profile(root, reference, config, manifest)
            LOGGER.info(
                "Reference Profile %s built from %d records", profile.id, profile.reference_size
            )
        if args.command == "profile":
            return
        pool = load_development_window(root, "new_data_pool", manifest=manifest)
        save_scenarios(root, reference, pool, config, manifest)
        if args.command == "scenarios":
            return
        checks = [check_window(root, name, config, manifest, profile) for name in names]
        write_comparison(root, checks, config)
        write_atomic(
            root / DRIFT_REPORTS / "diagnostics.json",
            json_bytes(diagnostic(reference, pool, profile, config)),
        )
    for check in checks:
        write_results(root, check, config)
        if not args.local_only:
            track(
                root, args.tracking_uri, check, check_id, config, comparison=args.command == "run"
            )
    decision_out = getattr(args, "decision_out", None)
    for check in checks:
        publish_decision(root, check.scenario, check_id, check.summary, decision_out)
        LOGGER.info("%s", json.dumps({"check_id": check_id, **check.summary}))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--check-id", help="Unique check identifier supplied by the caller")
    parser.add_argument(
        "--local-only", action="store_true", help="Save local results without MLflow"
    )
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("profile")
    commands.add_parser("scenarios")
    check = commands.add_parser("check")
    check.add_argument("scenario")
    check.add_argument("--current", type=Path, help="External CSV with 15 features and no labels")
    check.add_argument(
        "--decision-out",
        type=Path,
        help="Optional run-isolated path to also write decision.json",
    )
    commands.add_parser("run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        execute(args)
    except (ValueError, OSError, mlflow.exceptions.MlflowException) as exc:
        parser.exit(1, f"Drift monitoring failed: {exc}\n")


if __name__ == "__main__":
    main()
