"""Sensor simulator: publishes one MQTT message per produced item.

Live scenario switches are read from a small control file (see control.py), so
a demo can change the factory while the stream keeps running:
    env_shift  degrees added to the hall temperature (data drift)
    stuck      name of a sensor that freezes (data-quality issue)
    inject     anomaly type to force on the next item(s)
    invalid    number of malformed messages to send
    rate       items per second
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from ..generator import GeneratorConfig, SensorGenerator

log = logging.getLogger("simulator")

MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
TOPIC = os.environ.get("MQTT_TOPIC", "factory/line1/sensors")
CONTROL_FILE = Path(os.environ.get("CONTROL_FILE", "data/control.json"))
DEFAULT_RATE = float(os.environ.get("RATE", "5"))
SEED = int(os.environ.get("SEED", "7"))
# Time-lapse: simulated seconds per production cycle (one item on every machine).
# 432 s -> 600 items = one simulated day; the drift window of 1,800 items then
# always covers three full daily temperature cycles (see DECISIONS D-15).
SIM_CYCLE_SECONDS = float(os.environ.get("SIM_CYCLE_SECONDS", "432"))


def read_control() -> dict:
    try:
        return json.loads(CONTROL_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_control(ctrl: dict) -> None:
    CONTROL_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONTROL_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(ctrl))
    os.replace(tmp, CONTROL_FILE)


def main() -> None:
    import paho.mqtt.client as mqtt

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    gen = SensorGenerator(GeneratorConfig(seed=SEED, cycle_seconds=SIM_CYCLE_SECONDS,
                                          start=datetime.now(timezone.utc).replace(microsecond=0)))
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sensor-simulator", protocol=mqtt.MQTTv311)
    while True:
        try:
            client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
            break
        except OSError as exc:
            log.warning("broker not reachable (%s), retrying", exc)
            time.sleep(2)
    client.loop_start()
    log.info("publishing to %s", TOPIC)

    sent, last_ctrl_check, ctrl = 0, 0.0, {}
    next_tick = time.monotonic()
    while True:
        if time.monotonic() - last_ctrl_check > 1.0:
            ctrl, last_ctrl_check = read_control(), time.monotonic()
            gen.env_shift_c = float(ctrl.get("env_shift", 0.0))
            gen.stuck_sensor = ctrl.get("stuck") or None

        if int(ctrl.get("invalid", 0)) > 0:
            client.publish(TOPIC, json.dumps({"machine_id": "M2", "temperature": "n/a"}), qos=1)
            ctrl["invalid"] = int(ctrl["invalid"]) - 1
            write_control(ctrl)

        force = None
        if int(ctrl.get("inject_count", 0)) > 0 and ctrl.get("inject"):
            force = ctrl["inject"]
            ctrl["inject_count"] = int(ctrl["inject_count"]) - 1
            write_control(ctrl)

        reading = gen.next_reading(force_anomaly=force)  # timestamp = simulated factory time
        client.publish(TOPIC, json.dumps(reading), qos=1)
        sent += 1
        if sent % 500 == 0:
            log.info("sent %d readings", sent)

        rate = float(ctrl.get("rate", DEFAULT_RATE))
        next_tick += 1.0 / max(rate, 0.1)
        sleep = next_tick - time.monotonic()
        if sleep > 0:
            time.sleep(sleep)
        else:
            next_tick = time.monotonic()


if __name__ == "__main__":
    main()
