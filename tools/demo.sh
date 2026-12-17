#!/usr/bin/env sh
# Scripted demo for the screen recording (about 6 minutes; cut to ~40 s for the slide).
# Start the system first:  RATE=20 docker compose up -d --build
# Then open http://localhost:8050 next to this terminal and run:  sh tools/demo.sh
set -e
EVENTS=${EVENTS:-reports/demo_events.log}
ctl() { docker compose exec -T simulator python -m iot_anomaly.simulator.control "$@" >/dev/null; echo "$(date -u +%FT%TZ) $*" >> "$EVENTS"; echo ">> $*"; }
say() { printf '\n=== %s\n' "$1"; }
: > "$EVENTS"

say "1. Normal production, 20 items/s, model v1"; ctl drift 0; ctl stuck off; ctl rate 20; sleep 20
say "2. Faulty items: overheating and bearing noise turn red, alert feed names the sensor"
ctl inject overheating 2; sleep 6; ctl inject bearing_noise 2; sleep 10
say "3. Data quality: the humidity sensor freezes -> held back, not scored"; ctl stuck humidity; sleep 8; ctl stuck off; sleep 4
say "4. Malformed message -> rejected by validation"; ctl invalid 1; sleep 4
say "5. Environment change: the hall gets 6 °C warmer -> PSI drift, more false alarms"; ctl drift 6; sleep 100
say "6. Retrain on the last 1,800 readings and promote v2 (no restart)"
echo "$(date -u +%FT%TZ) retrain start" >> "$EVENTS"
docker compose exec -T model-api python -m iot_anomaly.model.retrain --db /app/data/stream.db --window 1800 --promote | tee reports/retrain_output.json
echo "$(date -u +%FT%TZ) retrain promoted" >> "$EVENTS"
sleep 100
say "Done. Rollback if needed: docker compose exec model-api python -m iot_anomaly.model.retrain --rollback v1"
