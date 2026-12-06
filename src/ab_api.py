"""Flask application factory и HTTP REST API маршрутизатора A/B."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

import mlflow
from flask import Flask, jsonify, request
from mlflow import MlflowClient
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from src.ab_config import RouterSettings, load_router_settings, validate_experiment_id
from src.ab_models import ModelUnavailableError, RouterModelCache
from src.ab_service import ABRouterService
from src.ab_store import ABStore, ExperimentNotFoundError, StoreError

LOGGER = logging.getLogger(__name__)


def create_app(
    *,
    settings: RouterSettings | None = None,
    service: ABRouterService | None = None,
    root: Path | None = None,
    preload: bool = True,
) -> Flask:
    resolved_root = (root or Path.cwd()).resolve()
    cfg = settings or load_router_settings(resolved_root)
    if service is None:
        mlflow.set_tracking_uri(cfg.tracking_uri)
        mlflow.set_registry_uri(cfg.tracking_uri)
        client = MlflowClient(tracking_uri=cfg.tracking_uri, registry_uri=cfg.tracking_uri)
        store = ABStore(cfg.db_path)
        cache = RouterModelCache(client, verify_topology_on_predict=cfg.verify_topology_on_predict)
        router_service = ABRouterService(cfg, store, cache)
    else:
        router_service = service

    if preload:
        try:
            router_service.preload_active_experiments()
        except ModelUnavailableError:
            LOGGER.warning("Active experiment models were not ready during startup preload")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_content_length_bytes
    app.config["JSON_SORT_KEYS"] = False
    app.extensions["ab_service"] = router_service

    @app.errorhandler(RequestEntityTooLarge)
    def _handle_too_large(_: RequestEntityTooLarge) -> tuple[Any, int]:
        return jsonify(
            {"error": "Request body exceeds size limit", "code": "payload_too_large", "status": 413}
        ), 413

    @app.errorhandler(BadRequest)
    def _handle_bad_request(_: BadRequest) -> tuple[Any, int]:
        return jsonify(
            {"error": "Malformed JSON request", "code": "invalid_json", "status": 400}
        ), 400

    @app.errorhandler(Exception)
    def _handle_unexpected(exc: Exception) -> tuple[Any, int]:
        LOGGER.exception("Unhandled Flask error: %s", exc)
        return jsonify(
            {"error": "Internal router error", "code": "internal_error", "status": 500}
        ), 500

    @app.get("/health")
    def health() -> tuple[Any, int]:
        return jsonify({"status": "ok", "service": "ab-router"}), 200

    @app.get("/ready")
    def ready() -> tuple[Any, int]:
        try:
            return jsonify(router_service.ready_check()), 200
        except (ModelUnavailableError, StoreError) as exc:
            return jsonify({"error": str(exc), "code": "not_ready", "status": 503}), 503

    @app.get("/experiments/<experiment_id>")
    def experiment_details(experiment_id: str) -> tuple[Any, int]:
        try:
            valid_id = validate_experiment_id(experiment_id)
            return jsonify(router_service.get_experiment_info(valid_id)), 200
        except ExperimentNotFoundError as exc:
            return jsonify({"error": str(exc), "code": "experiment_not_found", "status": 404}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc), "code": "invalid_experiment_id", "status": 422}), 422
        except StoreError as exc:
            return jsonify({"error": str(exc), "code": "service_unavailable", "status": 503}), 503

    @app.get("/experiments/<experiment_id>/stats")
    def experiment_stats(experiment_id: str) -> tuple[Any, int]:
        try:
            valid_id = validate_experiment_id(experiment_id)
            return jsonify(router_service.get_experiment_stats(valid_id)), 200
        except ExperimentNotFoundError as exc:
            return jsonify({"error": str(exc), "code": "experiment_not_found", "status": 404}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc), "code": "invalid_experiment_id", "status": 422}), 422
        except StoreError as exc:
            return jsonify({"error": str(exc), "code": "service_unavailable", "status": 503}), 503

    @app.post("/predict")
    def predict_endpoint() -> tuple[Any, int]:
        if not request.is_json:
            return jsonify(
                {
                    "error": "Content-Type must be application/json",
                    "code": "invalid_content_type",
                    "status": 400,
                }
            ), 400
        payload = request.get_json(silent=False)
        body, status = router_service.predict_request(payload)
        return jsonify(body), status

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--host", default=os.environ.get("AB_HOST"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ["AB_PORT"]) if os.environ.get("AB_PORT") else None,
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(os.environ["AB_DB_PATH"]) if os.environ.get("AB_DB_PATH") else None,
    )
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    root = args.root.resolve()
    base = load_router_settings(root, args.config)
    settings = RouterSettings(
        host=args.host or base.host,
        port=args.port or base.port,
        db_path=(root / args.db_path).resolve()
        if args.db_path and not args.db_path.is_absolute()
        else (args.db_path or base.db_path),
        tracking_uri=(args.tracking_uri or base.tracking_uri).rstrip("/"),
        model_name=base.model_name,
        data_fingerprint=base.data_fingerprint,
        schema_version=base.schema_version,
        positive_class=base.positive_class,
        threshold=base.threshold,
        assignment_seed=base.assignment_seed,
        assignment_algorithm=base.assignment_algorithm,
        max_content_length_bytes=base.max_content_length_bytes,
        verify_topology_on_predict=base.verify_topology_on_predict,
        demo_mlflow_experiment=base.demo_mlflow_experiment,
        evaluation_protocol_draft=base.evaluation_protocol_draft,
    )
    app = create_app(settings=settings, root=root, preload=True)
    app.run(host=settings.host, port=settings.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
