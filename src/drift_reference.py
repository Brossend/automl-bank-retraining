"""Построение, проверка и применение неизменяемого Reference Profile."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DIR
from src.drift import Buckets, FeaturePSI, compare_feature, numeric_buckets, smoothed_shares
from src.drift_config import DRIFT_DATA, DriftConfig
from src.integrity import DataManifest, IntegrityError, fingerprint
from src.schema import CATEGORIES, NUMERIC_RANGES, validate_values

PROFILE_PATH = DRIFT_DATA / "reference_profile.json"
REFERENCE_CSV = (PROCESSED_DIR / "reference.csv").as_posix()


@dataclass(frozen=True)
class FeatureReference:
    buckets: Buckets
    reference_counts: list[int]
    reference_shares: list[float]


@dataclass(frozen=True)
class ReferenceProfile:
    schema_version: str
    dataset_fingerprint: str
    reference_sha256: str
    reference_size: int
    psi_config: dict[str, object]
    features: dict[str, FeatureReference]

    def document(self) -> dict[str, object]:
        body = asdict(self)
        return {**body, "profile_fingerprint": fingerprint(body)}

    @property
    def id(self) -> str:
        return fingerprint(asdict(self))


def validated_features(frame: pd.DataFrame, config: DriftConfig) -> pd.DataFrame:
    if frame.empty or tuple(frame.columns) != config.monitored_features:
        raise IntegrityError("Expected a non-empty window with exactly the 15 model features")
    return validate_values(frame, NUMERIC_RANGES)


def build_profile(
    frame: pd.DataFrame, config: DriftConfig, manifest: DataManifest
) -> ReferenceProfile:
    features = validated_features(frame, config)
    statistics = {}
    for name in config.monitored_features:
        buckets = (
            Buckets("categorical", CATEGORIES[name])
            if name in CATEGORIES
            else numeric_buckets(
                features[name], config.numeric_bins, -1 if name == "pdays" else None
            )
        )
        counts = buckets.counts(features[name])
        statistics[name] = FeatureReference(
            buckets, counts, smoothed_shares(counts, config.epsilon)
        )
    return ReferenceProfile(
        config.schema_version,
        manifest.fingerprint,
        manifest.files[REFERENCE_CSV],
        len(frame),
        config.psi_settings(),
        statistics,
    )


def load_profile(root: Path, config: DriftConfig, manifest: DataManifest) -> ReferenceProfile:
    try:
        raw = json.loads((root / PROFILE_PATH).read_bytes())
        expected_id = raw.pop("profile_fingerprint")
        if expected_id != fingerprint(raw):
            raise IntegrityError("Reference Profile fingerprint does not match its contents")
        if (
            raw["schema_version"] != config.schema_version
            or raw["dataset_fingerprint"] != manifest.fingerprint
            or raw["reference_sha256"] != manifest.files[REFERENCE_CSV]
            or raw["reference_size"] != manifest.counts["reference"]["rows"]
            or raw["psi_config"] != config.psi_settings()
            or tuple(raw["features"]) != config.monitored_features
        ):
            raise IntegrityError(
                "Reference Profile differs from the approved manifest or PSI configuration"
            )
        features = {}
        for name, profile in raw.pop("features").items():
            bins = profile["buckets"]
            buckets = Buckets(
                bins["kind"],
                tuple(bins["labels"]),
                tuple(bins["cuts"]),
                bins["constant"],
                bins["sentinel"],
            )
            counts = profile["reference_counts"]
            shares = profile["reference_shares"]
            if (
                len(buckets.labels) != len(counts)
                or any(type(count) is not int for count in counts)
                or sum(counts) != raw["reference_size"]
                or shares != smoothed_shares(counts, config.epsilon)
                or not valid_buckets(name, buckets)
            ):
                raise IntegrityError(f"Invalid Reference Profile bins for {name}")
            features[name] = FeatureReference(buckets, counts, shares)
        return ReferenceProfile(features=features, **raw)
    except (TypeError, KeyError, AttributeError, OSError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"Invalid Reference Profile: {exc}") from exc


def valid_buckets(name: str, buckets: Buckets) -> bool:
    if name in CATEGORIES:
        return buckets == Buckets("categorical", CATEGORIES[name])
    sentinel = -1 if name == "pdays" else None
    size = (3 if buckets.constant is not None else len(buckets.cuts) + 1) + int(
        sentinel is not None
    )
    return (
        buckets.kind == "numeric"
        and buckets.sentinel == sentinel
        and len(buckets.labels) == size
        and len(set(buckets.labels)) == size
        and all(math.isfinite(cut) for cut in buckets.cuts)
        and tuple(sorted(set(buckets.cuts))) == buckets.cuts
        and (
            buckets.constant is None
            or (type(buckets.constant) is int and not buckets.cuts and buckets.constant != sentinel)
        )
    )


def compare_window(
    profile: ReferenceProfile, frame: pd.DataFrame, config: DriftConfig
) -> list[FeaturePSI]:
    if len(frame) < config.minimum_window_size:
        raise IntegrityError(
            f"Current window has {len(frame)} rows, minimum is {config.minimum_window_size}"
        )
    current = validated_features(frame, config)
    return [
        compare_feature(
            name,
            reference.buckets,
            reference.reference_counts,
            reference.buckets.counts(current[name]),
            config.epsilon,
            config.psi_threshold,
        )
        for name, reference in profile.features.items()
    ]
