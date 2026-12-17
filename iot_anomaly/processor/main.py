"""Stream processor: MQTT -> validate -> data-quality guards -> model API -> storage.

- Subscribes to the sensor topic with QoS 1 and a persistent session, so the
  broker keeps messages while the processor restarts (no data loss).
- Micro-batches up to BATCH_MAX readings or BATCH_WAIT seconds, then calls the
  model service once per batch (fewer HTTP round trips at high rates).
- If the model service is down, the batch is retried with exponential back-off;
  nothing is dropped.
- Every DRIFT_EVERY seconds it compares the latest DRIFT_WINDOW readings with the
  active model's training distribution (PSI) and stores the result.
- Exposes Prometheus metrics on METRICS_PORT.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from datetime import datetime, timezone

import numpy as np
import requests
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from ..model import registry
from ..monitoring import drift
from ..monitoring.quality import StuckSensorDetector
from ..schema import FEATURES, ValidationError, validate_reading
from . import storage

log = logging.getLogger("processor")

MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
TOPIC = os.environ.get("MQTT_TOPIC", "factory/line1/sensors")
API_URL = os.environ.get("API_URL", "http://localhost:8000")
API_KEY = os.environ.get("API_KEY", "")
DB_PATH = os.environ.get("DB_PATH", "data/stream.db")
BATCH_MAX = int(os.environ.get("BATCH_MAX", "100"))
BATCH_WAIT = float(os.environ.get("BATCH_WAIT", "0.5"))
DRIFT_EVERY = float(os.environ.get("DRIFT_EVERY", "15"))
# Counted in readings: 1,800 = 3 days only at the demo speed (600 items per simulated day).
# At a real line speed set it to the readings of 3 days, or the daily cycle causes false drift.
DRIFT_WINDOW = int(os.environ.get("DRIFT_WINDOW", "1800"))
METRICS_PORT = int(os.environ.get("METRICS_PORT", "9101"))

CONSUMED = Counter("proc_messages_total", "Messages received from the broker")
INVALID = Counter("proc_invalid_total", "Messages rejected by validation")
STUCK = Counter("proc_stuck_sensor_total", "Readings held back because a sensor is stuck")
SCORED = Counter("proc_scored_total", "Readings scored by the model service")
ALERTS = Counter("proc_alerts_total", "Anomaly alerts raised")
API_ERRORS = Counter("proc_api_errors_total", "Failed calls to the model service")
BATCH_LAT = Histogram("proc_batch_latency_seconds", "Model service round trip per batch")
QUEUE = Gauge("proc_queue_size", "Messages waiting to be processed")
PSI = Gauge("proc_psi", "Population Stability Index per feature", ["feature"])


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Processor:
    def __init__(self, db_path: str = DB_PATH, api_url: str = API_URL):
        self.db = storage.connect(db_path)
        self.api_url = api_url.rstrip("/")
        self.session = requests.Session()
        if API_KEY:
            self.session.headers["X-API-Key"] = API_KEY
        self.inbox: queue.Queue[bytes] = queue.Queue()
        self.stuck = StuckSensorDetector()
        self._last_drift = 0.0
        self.stats = {"scored": 0, "alerts": 0, "invalid": 0, "stuck": 0}

    # ---------------------------------------------------------------- intake
    def on_message(self, _client, _userdata, msg) -> None:
        CONSUMED.inc()
        self.inbox.put(msg.payload)

    def _next_batch(self) -> list[bytes]:
        batch = [self.inbox.get()]
        deadline = time.monotonic() + BATCH_WAIT
        while len(batch) < BATCH_MAX:
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                break
            try:
                batch.append(self.inbox.get(timeout=timeout))
            except queue.Empty:
                break
        QUEUE.set(self.inbox.qsize())
        return batch

    # ------------------------------------------------------------ processing
    def _quality_issue(self, kind: str, detail: str, machine: str | None, payload: str) -> None:
        self.db.execute("INSERT INTO quality_issues(ts, machine_id, kind, detail, payload) VALUES (?,?,?,?,?)",
                        (now_iso(), machine, kind, detail, payload[:500]))

    def _score(self, readings: list[dict]) -> dict:
        delay = 0.5
        while True:
            try:
                t0 = time.perf_counter()
                r = self.session.post(f"{self.api_url}/v1/predict", json={"readings": readings}, timeout=10)
                BATCH_LAT.observe(time.perf_counter() - t0)
                if r.status_code == 200:
                    return r.json()
                log.warning("model service answered %s: %s", r.status_code, r.text[:200])
            except requests.RequestException as exc:
                log.warning("model service unreachable: %s", exc)
            API_ERRORS.inc()
            time.sleep(delay)
            delay = min(delay * 2, 30)

    def process(self, raw_batch: list[bytes]) -> None:
        valid = []
        for raw in raw_batch:
            text = raw.decode("utf-8", errors="replace")
            obj = None
            try:
                obj = json.loads(text)
                reading = validate_reading(obj)
                reading["label"] = obj.get("label")  # ground truth of the simulator, never sent to the model
            except (json.JSONDecodeError, ValidationError) as exc:
                INVALID.inc()
                self.stats["invalid"] += 1
                machine = str(obj.get("machine_id")) if isinstance(obj, dict) else None
                self._quality_issue("invalid_message", str(exc), machine, text)
                continue
            stuck = self.stuck.check(reading)
            if stuck:
                STUCK.inc()
                self.stats["stuck"] += 1
                self._quality_issue("stuck_sensor", f"{', '.join(stuck)} repeats the same value",
                                    reading["machine_id"], text)
                continue
            valid.append(reading)
        if valid:
            payload = [{k: v for k, v in r.items() if k != "label"} for r in valid]
            result = self._score(payload)
            version = result["model_version"]
            rows, alerts = [], []
            ts_proc = now_iso()
            for r, p in zip(valid, result["predictions"]):
                rows.append((r["item_id"], r["machine_id"], r["timestamp"], r["temperature"], r["humidity"],
                             r["sound"], p["anomaly_score"], int(p["is_anomaly"]), p["main_driver"], p["driver_z"],
                             version, r["label"], ts_proc))
                if p["is_anomaly"]:
                    alerts.append((r["item_id"], r["machine_id"], r["timestamp"], p["anomaly_score"],
                                   p["main_driver"], p["driver_z"], version))
            self.db.executemany(
                "INSERT OR IGNORE INTO readings(item_id, machine_id, ts, temperature, humidity, sound, anomaly_score,"
                " is_anomaly, main_driver, driver_z, model_version, label, processed_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            self.db.executemany(
                "INSERT INTO alerts(item_id, machine_id, ts, anomaly_score, main_driver, driver_z, model_version)"
                " VALUES (?,?,?,?,?,?,?)", alerts)
            SCORED.inc(len(rows))
            ALERTS.inc(len(alerts))
            self.stats["scored"] += len(rows)
            self.stats["alerts"] += len(alerts)
            for a in alerts:
                log.info("ALERT %s on %s score=%.2f driver=%s (%+.1f sd)", a[0], a[1], a[3], a[4], a[5])
        self.db.executemany("INSERT OR REPLACE INTO processor_stats(key, value) VALUES (?,?)",
                            [(k, float(v)) for k, v in self.stats.items()] + [("updated", time.time())])
        self.db.commit()

    # ----------------------------------------------------------------- drift
    def check_drift(self, force: bool = False) -> dict | None:
        if not force and time.monotonic() - self._last_drift < DRIFT_EVERY:
            return None
        self._last_drift = time.monotonic()
        try:
            model = registry.load()
        except FileNotFoundError:
            return None
        version = model.metadata.get("version")
        rows = self.db.execute(
            "SELECT temperature, humidity, sound FROM readings ORDER BY id DESC LIMIT ?", (DRIFT_WINDOW,)
        ).fetchall()
        if len(rows) < DRIFT_WINDOW:  # judge only full windows (3 simulated days)
            return None
        X = np.array([tuple(r) for r in rows], dtype=float)
        values = {f: drift.psi(X[:, j], model.reference_bins[f], model.reference_freq[f])
                  for j, f in enumerate(FEATURES)}
        worst = drift.status(max(values.values()))
        for f, v in values.items():
            PSI.labels(f).set(v)
        self.db.execute(
            "INSERT INTO drift_checks(checked_at, model_version, window_size, psi_temperature, psi_humidity,"
            " psi_sound, status) VALUES (?,?,?,?,?,?,?)",
            (now_iso(), version, len(rows), values["temperature"], values["humidity"], values["sound"], worst))
        self.db.commit()
        if worst != "stable":
            log.warning("input drift status=%s psi=%s (model %s)", worst,
                        {k: round(v, 3) for k, v in values.items()}, version)
        return {"status": worst, **values}

    def run_forever(self) -> None:
        while True:
            self.process(self._next_batch())
            self.check_drift()


def main() -> None:
    import paho.mqtt.client as mqtt

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    start_http_server(METRICS_PORT)
    proc = Processor()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="stream-processor",
                         clean_session=False, protocol=mqtt.MQTTv311)
    client.on_connect = lambda c, *_: (c.subscribe(TOPIC, qos=1), log.info("subscribed to %s", TOPIC))
    client.on_message = proc.on_message
    while True:
        try:
            client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
            break
        except OSError as exc:
            log.warning("broker not reachable (%s), retrying", exc)
            time.sleep(2)
    client.loop_start()
    proc.run_forever()


if __name__ == "__main__":
    main()
