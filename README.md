# IoT anomaly detection: from model to production

Course project DLBDSMTP01 (IU), task 1. A factory line produces items on three machines.
Every item passes three sensors (temperature, humidity, sound). The system scores each
item in real time and flags faulty ones, so the operator can pull them off the line.

The focus is the production side: streaming ingestion, a model behind a REST API,
data-quality checks, drift monitoring, versioned models with hot swap and rollback,
and one-command reproducibility.

![System design](docs/architecture.png)

## Quick start

Requirements: Docker with Compose v2. Nothing else.

```bash
RATE=20 docker compose up -d --build     # trains model v1 on first start, then streams
open http://localhost:8050               # dashboard (Linux: xdg-open)
sh tools/demo.sh                         # scripted 6-minute scenario (faults, frozen sensor, drift, retrain)
docker compose down -v                   # stop and delete all data
```

Optional Prometheus: `docker compose --profile monitoring up -d`, then http://localhost:9090.

## Services

| Service | What it does | Port |
|---|---|---|
| `broker` | Eclipse Mosquitto MQTT broker, topic `factory/line1/sensors`, QoS 1 | 1883 |
| `simulator` | Publishes one JSON message per produced item; scenario switches via `iot_anomaly/simulator/control.py` | |
| `trainer` | One-off: generates 14 days of history, compares three detectors, registers and promotes `v1` | |
| `model-api` | Flask + gunicorn REST service, loads the active model from the registry, reloads on change | 8000 |
| `stream-processor` | Validates messages, holds back frozen sensors, micro-batches (100 readings or 0.5 s), calls the API with retry and backoff, stores results, checks drift every 15 s | 9101 (metrics) |
| `dashboard` | Live charts, alert feed, drift status and live precision/recall against the simulator's ground truth | 8050 |
| `prometheus` | Optional, scrapes `/metrics` of the API and the processor | 9090 |

## Model service API

Full description: [docs/openapi.yaml](docs/openapi.yaml). Header `X-API-Key` is required
when `API_KEY` is set (Compose default `change-me`; change it outside a demo).

```bash
curl -s localhost:8000/v1/predict -H 'X-API-Key: change-me' -H 'Content-Type: application/json' \
  -d '{"item_id":"M1-1","machine_id":"M1","timestamp":"2026-12-17T08:00:00Z",
       "temperature":72.5,"humidity":45.0,"sound":77.0}'
# {"anomaly_score":0.94,"is_anomaly":true,"main_driver":"temperature","driver_z":3.75,
#  "model_version":"v1",...}
```

Batches: `{"readings": [...]}` with up to 1,000 readings. Errors: 400 (not JSON), 401 (key),
413 (batch too large), 422 (a reading failed validation, with the index and reason).

## Data

Synthetic, from `iot_anomaly/generator.py` (seeded, reproducible). Normal items follow a
daily hall-temperature cycle, two product variants (heavy items run 4 °C warmer and 4 dB
louder) and small machine offsets. About 1 % of items are faulty, of four kinds:

| Fault | Signature |
|---|---|
| overheating | temperature +7 to +12 °C, sound +1 to +3 dB |
| bearing noise | sound +8 to +14 dB |
| humidity ingress | humidity +12 to +20 % |
| decoupled | temperature +3 to +5 °C while sound drops 3 to 5 dB (breaks the usual correlation) |

The simulator also produces frozen sensors and malformed messages on demand.

## Model

Three detectors that all train without labels were compared on a time-based split
(days 1–10 train, 11–12 validation, 13–14 test). Validation labels were used for two
choices only, the model (by average precision) and its threshold; the test days were used
only for measurement. Retraining in production needs no labels.

| Detector | Validation ROC-AUC | Validation average precision |
|---|---|---|
| z-score per sensor (baseline) | 0.971 | 0.763 |
| **Robust Mahalanobis distance (MinCovDet)** | **0.997** | **0.938** |
| Isolation Forest | 0.981 | 0.435 |

Threshold: best F1 on validation with at most 10 false alarms per 1,000 normal items.
Test result (days 13–14, 25,921 items): precision 0.902, recall 0.868, F1 0.885,
0.9 false alarms per 1,000 normal items. Recall by fault: overheating 0.746,
bearing noise 0.965, humidity ingress 1.0, decoupled 0.8. Every alert names the sensor
that deviates most (`main_driver`, in standard deviations).

Details: `reports/metrics.json`, `reports/model_comparison.csv`, figures in `reports/`.

## Monitoring and retraining

* **Data quality:** schema and range validation; a sensor repeating the same value
  15 times is treated as frozen and those readings are held back in `quality_issues`.
* **Drift:** Population Stability Index of each sensor over the last 1,800 readings
  (three simulated days at the demo speed of 600 items per simulated day) against the
  training deciles; < 0.10 stable, 0.10–0.25 watch,
  > 0.25 drift.
* **Service:** Prometheus metrics for request status, latency, scored readings,
  anomalies by sensor and the active model version.
* **Retraining:** `python -m iot_anomaly.model.retrain --window 1800` trains a candidate on
  the latest readings, without labels: the threshold keeps the training alarm share of the
  active model. A human promotes it (`--promote`); `--rollback v1` switches back. The API
  picks up the new version within 2 seconds without a restart.

## Measured in the scripted demo

One run of `tools/demo.sh` at 20 items per second (`reports/demo_run.json`, computed by
`tools/demo_report.py` from the stored stream; video: `docs/demo/demo_clip.mp4`):

| Phase | Model | False alarms per 1,000 normal items | Recall on faulty items |
|---|---|---|---|
| Normal hall | v1 | 0.0 | 0.91 (10 of 11) |
| Hall 6 °C warmer | v1 | 70.1 | 1.0 (14 of 14) |
| After retraining | v2 | 3.2 | 0.97 (28 of 29) |

* PSI drift alert 39 seconds after the change (temperature 0.34, humidity 0.39).
* New model scored the first reading 1.1 seconds after promotion, without a restart.
* 7,865 messages checked, 0 lost (every item number arrived once, scored or held back).
* 126 readings of the frozen humidity sensor held back, 1 malformed message rejected.

Model service on one container, client on the same host (`reports/benchmark.json`,
`python tools/benchmark.py`, run while the stream was live): single reading p50 1.4 ms,
p95 1.8 ms, p99 2.9 ms; batches of 100: about 30,000 readings per second.
End to end (MQTT → processor → API → SQLite) the stack kept up with 200 items per second,
with a backlog under one second (`reports/throughput.json`).

## Reproducibility

* All dependencies pinned in `requirements.txt`; one Docker image for all services.
* Seeds fixed for data, models and the simulator.
* `pytest` runs the tests (schema, model, registry, API, processor, monitoring,
  retraining); GitHub Actions runs them and builds the image on every push.

## Limitations

* Synthetic data: the results show that the pipeline works, not how real sensors behave.
* The model does not know the product variant; a hot standard item can look like a
  normal heavy item, which is why overheating has the lowest recall. Next step: take the
  variant from the MES as an input.
* PSI sees changes of the input distribution only. A change of what counts as a fault
  needs operator feedback on alerts.
* Scaling was not measured: everything ran on one laptop, with the load client on the same
  host. SQLite has a single writer and becomes the bottleneck first. Several lines would need
  a time-series database (for example TimescaleDB), a managed broker and several API
  containers behind a load balancer.
* The drift window counts readings, not time. 1,800 readings are three days only at the
  sped-up demo speed; at a real line speed of 12,960 items a day they are about 3.3 hours,
  which would bring back false drift alarms. In a plant the window should be set in time
  (three days), and the price of no false alarms is a slower alert.
* Retraining on 1,800 readings covers three days; a seasonal change needs a longer window.

## Layout

```
iot_anomaly/      generator, schema, model (detectors, registry, train, retrain),
                  api, processor, simulator, monitoring, dashboard
tests/            pytest suite
tools/            demo script, benchmark, dashboard capture, architecture drawing
docs/             architecture.png, openapi.yaml
reports/          metrics and figures from the last training and demo run
```
