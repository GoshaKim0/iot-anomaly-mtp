"""Model as a service: REST API for anomaly scores (Flask).

Endpoints (contract in docs/openapi.yaml)
    GET  /health        liveness + active model version
    GET  /v1/model      metadata of the active model version (model card)
    POST /v1/predict    one reading (JSON object) or {"readings": [...]} (max 1,000)
    GET  /metrics       Prometheus metrics (requests, latency, anomalies, model version)

The service is stateless: the model is read from the registry, and every worker
checks the registry's CURRENT pointer every few seconds. Promoting or rolling
back a version therefore needs no restart and no downtime.
Run in production with Gunicorn:  gunicorn -w 2 -b 0.0.0.0:8000 iot_anomaly.api.app:app
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np
from flask import Flask, Response, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from ..model import registry
from ..schema import FEATURES, ValidationError, validate_reading

MAX_BATCH = 1000
RELOAD_CHECK_SECONDS = float(os.environ.get("RELOAD_CHECK_SECONDS", "2"))

REQUESTS = Counter("api_requests_total", "Prediction requests", ["status"])
READINGS = Counter("api_readings_scored_total", "Readings scored")
ANOMALIES = Counter("api_anomalies_total", "Readings flagged as anomalous", ["main_driver"])
LATENCY = Histogram("api_predict_latency_seconds", "Latency of /v1/predict",
                    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1))
MODEL_VERSION = Gauge("api_model_version", "Active model version number")


class ModelHolder:
    """Keeps the active model and swaps it atomically when CURRENT changes."""

    def __init__(self):
        self._lock = threading.Lock()
        self.model = None
        self.version: str | None = None
        self._last_check = 0.0

    def get(self):
        now = time.monotonic()
        if self.model is None or now - self._last_check >= RELOAD_CHECK_SECONDS:
            self._last_check = now
            current = registry.current_version()
            if current and current != self.version:
                with self._lock:
                    if current != self.version:
                        new_model = registry.load(current)  # load first, then swap
                        self.model, self.version = new_model, current
                        MODEL_VERSION.set(int(current[1:]))
                        app.logger.info("model %s is now active", current)
        if self.model is None:
            raise FileNotFoundError("no model promoted in registry")
        return self.model, self.version


app = Flask(__name__)
holder = ModelHolder()


def _check_api_key():
    expected = os.environ.get("API_KEY")
    if expected and request.headers.get("X-API-Key") != expected:
        return jsonify(error="missing or wrong X-API-Key"), 401
    return None


@app.get("/health")
def health():
    try:
        _, version = holder.get()
        return jsonify(status="ok", model_version=version)
    except FileNotFoundError:
        return jsonify(status="no_model"), 503


@app.get("/v1/model")
def model_info():
    denied = _check_api_key()
    if denied:
        return denied
    model, _ = holder.get()
    return jsonify(model.metadata)


@app.post("/v1/predict")
def predict():
    start = time.perf_counter()
    denied = _check_api_key()
    if denied:
        REQUESTS.labels("401").inc()
        return denied
    body = request.get_json(silent=True)
    if body is None:
        REQUESTS.labels("400").inc()
        return jsonify(error="body must be JSON"), 400
    single = isinstance(body, dict) and "readings" not in body
    readings = [body] if single else body.get("readings") if isinstance(body, dict) else None
    if not isinstance(readings, list) or not readings:
        REQUESTS.labels("400").inc()
        return jsonify(error='send one reading or {"readings": [...]}'), 400
    if len(readings) > MAX_BATCH:
        REQUESTS.labels("413").inc()
        return jsonify(error=f"batch larger than {MAX_BATCH}"), 413
    clean, errors = [], []
    for i, r in enumerate(readings):
        try:
            clean.append(validate_reading(r))
        except ValidationError as exc:
            errors.append({"index": i, "error": str(exc)})
    if errors:
        REQUESTS.labels("422").inc()
        return jsonify(error="invalid reading(s)", details=errors), 422

    model, version = holder.get()
    X = np.array([[r[f] for f in FEATURES] for r in clean])
    preds = model.predict(X)
    for r, p in zip(clean, preds):
        p["item_id"], p["machine_id"] = r["item_id"], r["machine_id"]
        if p["is_anomaly"]:
            ANOMALIES.labels(p["main_driver"]).inc()
    READINGS.inc(len(preds))
    REQUESTS.labels("200").inc()
    LATENCY.observe(time.perf_counter() - start)
    payload = {"model_version": version, "threshold_score": 0.5}
    if single:
        payload.update(preds[0])
    else:
        payload["predictions"] = preds
    return jsonify(payload)


@app.get("/metrics")
def metrics():
    try:
        holder.get()
    except FileNotFoundError:
        pass
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
