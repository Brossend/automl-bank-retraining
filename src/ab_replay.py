"""Воспроизводимый HTTP replay контрольной выборки A/B Test через Flask Router."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import requests

from src.ab_assignment import assign_group
from src.ab_config import ExperimentConfig
from src.ab_evaluation import (
    EvaluationError,
    EvaluationProtocol,
    deterministic_request_id,
    features_map_from_frame,
)
from src.ab_store import ABStore

LOGGER = logging.getLogger(__name__)


class ReplayError(RuntimeError):
    """Критическая ошибка выполнения HTTP replay."""


def _fetch_json(
    session: requests.Session, url: str, timeout: float = 15.0
) -> tuple[int, dict[str, Any]]:
    resp = session.get(url, timeout=timeout)
    try:
        body = dict(resp.json())
    except ValueError:
        body = {"raw": resp.text}
    return int(resp.status_code), body


def _post_predict_with_retry(
    session: requests.Session,
    predict_url: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    max_retries: int,
) -> tuple[int, dict[str, Any], int]:
    """Отправить POST /predict с ограниченным retry на транзиентные сбои без смены request_id."""
    attempts = 0
    while True:
        attempts += 1
        try:
            resp = session.post(predict_url, json=payload, timeout=timeout)
            try:
                body = dict(resp.json())
            except ValueError:
                body = {"raw": resp.text}
            if resp.status_code in {500, 502, 503, 504} and attempts <= max_retries:
                time.sleep(min(0.25 * attempts, 1.0))
                continue
            return int(resp.status_code), body, attempts - 1
        except requests.RequestException as exc:
            if attempts <= max_retries:
                time.sleep(min(0.25 * attempts, 1.0))
                continue
            raise ReplayError(
                f"HTTP replay failed for row_id={payload.get('row_id')!r}: {exc}"
            ) from exc


def _validate_predict_response(
    *,
    status: int,
    body: dict[str, Any],
    config: ExperimentConfig,
    request_id: str,
    assignment_unit_id: str,
) -> None:
    if status != 200:
        raise ReplayError(f"Expected HTTP 200 for {request_id}, got {status}: {body}")
    expected = assign_group(config, assignment_unit_id)
    if body.get("experiment_id") != config.experiment_id:
        raise ReplayError(f"Mismatched experiment_id in Flask response: {body}")
    if body.get("request_id") != request_id:
        raise ReplayError(f"Mismatched request_id in Flask response: {body}")
    if body.get("group") != expected.group:
        raise ReplayError(
            f"Router assigned {body.get('group')!r} for unit {assignment_unit_id!r}, "
            f"expected {expected.group!r}"
        )
    if str(body.get("model_version")) != expected.model_version:
        raise ReplayError(
            f"Router used model_version={body.get('model_version')!r}, "
            f"expected {expected.model_version!r}"
        )
    if body.get("config_fingerprint") != config.config_fingerprint:
        raise ReplayError("Router config_fingerprint disagrees with evaluation protocol")
    prob = float(body["probability_yes"])
    pred = int(body["prediction"])
    threshold = float(body["threshold"])
    if threshold != expected.threshold or not 0.0 <= prob <= 1.0 or pred not in (0, 1):
        raise ReplayError(f"Invalid prediction/probability payload: {body}")
    if pred != (1 if prob >= threshold else 0):
        raise ReplayError(f"Prediction disagrees with fixed threshold {threshold}: {body}")


def run_http_replay(
    *,
    base_url: str,
    protocol: EvaluationProtocol,
    features_df: pd.DataFrame,
    store: ABStore,
    workers: int = 4,
    timeout: float = 15.0,
    max_retries: int = 2,
    resume: bool = True,
) -> dict[str, Any]:
    """Прогнать все наблюдения holdout (без меток y) через работающий Flask API."""
    if workers < 1 or workers > 4:
        raise ValueError("HTTP replay workers must be between 1 and 4")

    normalized_url = base_url.rstrip("/")
    config = protocol.to_experiment_config()

    stored = store.get_experiment(protocol.experiment_id)
    if stored.status != "active":
        raise EvaluationError(
            f"Evaluation experiment {protocol.experiment_id!r} must be active before replay "
            f"(status={stored.status!r})"
        )
    if stored.config != config:
        raise EvaluationError("Stored evaluation experiment disagrees with approved protocol")

    with requests.Session() as probe:
        ready_st, ready_body = _fetch_json(probe, f"{normalized_url}/ready", timeout=timeout)
        if ready_st != 200 or ready_body.get("status") != "ready":
            raise ReplayError(f"Flask router /ready check failed: {ready_st} {ready_body}")
        exp_st, exp_body = _fetch_json(
            probe, f"{normalized_url}/experiments/{protocol.experiment_id}", timeout=timeout
        )
        if exp_st != 200 or exp_body.get("config_fingerprint") != config.config_fingerprint:
            raise ReplayError(
                f"Flask router does not serve the approved active evaluation experiment: "
                f"{exp_st} {exp_body}"
            )

    existing_rows: set[str] = set()
    if resume:
        existing_rows = store.existing_row_ids(protocol.experiment_id)

    features_map = features_map_from_frame(features_df)
    all_rows = [
        (str(r["row_id"]), str(r["feature_group_id"]))
        for r in features_df[["row_id", "feature_group_id"]].to_dict(orient="records")
    ]
    pending = [(rid, gid) for rid, gid in all_rows if rid not in existing_rows]

    started = time.perf_counter()
    http_sent = 0
    retries_total = 0
    lock = threading.Lock()
    local_sessions = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(local_sessions, "session", None)
        if sess is None:
            sess = requests.Session()
            local_sessions.session = sess
        return sess

    sessions_to_close: list[requests.Session] = []

    def _process_one(item: tuple[str, str]) -> int:
        row_id, unit_id = item
        req_id = deterministic_request_id(config.experiment_id, row_id)
        payload = {
            "experiment_id": config.experiment_id,
            "request_id": req_id,
            "row_id": row_id,
            "assignment_unit_id": unit_id,
            "features": features_map[row_id],
        }
        sess = _get_session()
        with lock:
            if sess not in sessions_to_close:
                sessions_to_close.append(sess)
        st, body, retries = _post_predict_with_retry(
            sess,
            f"{normalized_url}/predict",
            payload,
            timeout=timeout,
            max_retries=max_retries,
        )
        _validate_predict_response(
            status=st,
            body=body,
            config=config,
            request_id=req_id,
            assignment_unit_id=unit_id,
        )
        return retries

    try:
        if workers == 1:
            for idx, item in enumerate(pending, start=1):
                retries_total += _process_one(item)
                http_sent += 1
                if idx % 1000 == 0 or idx == len(pending):
                    LOGGER.info("HTTP replay progress: %d/%d requests", idx, len(pending))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_process_one, item) for item in pending]
                done_count = 0
                for fut in as_completed(futures):
                    retries_total += fut.result()
                    http_sent += 1
                    done_count += 1
                    if done_count % 1000 == 0 or done_count == len(pending):
                        LOGGER.info(
                            "HTTP replay progress: %d/%d requests", done_count, len(pending)
                        )
    finally:
        for sess in sessions_to_close:
            sess.close()

    elapsed_sec = time.perf_counter() - started
    final_stats = store.stats(protocol.experiment_id)
    return {
        "experiment_id": protocol.experiment_id,
        "base_url": normalized_url,
        "total_expected_rows": len(all_rows),
        "resumed_existing_rows": len(existing_rows),
        "http_requests_sent": http_sent,
        "retries": retries_total,
        "workers": workers,
        "elapsed_seconds": elapsed_sec,
        "router_stats": final_stats,
    }
