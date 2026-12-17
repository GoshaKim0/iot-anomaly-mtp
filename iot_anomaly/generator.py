"""Synthetic sensor data for a wind-turbine component factory.

The generator encodes the shop-floor knowledge given in the task: temperature,
humidity and sound volume indicate a faulty production cycle. It produces one
reading per produced item and labels injected anomalies, so the model can be
evaluated with precision and recall.

Normal behaviour (per item):
- ambient temperature follows a daily cycle (24 °C ± 3 °C);
- each machine alternates between two component variants; the "heavy" variant
  runs hotter and louder (+4 °C, +4 dB), which makes the normal data bimodal;
- humidity falls when the hall is warmer;
- sound follows the machine temperature (they share the load).

Anomaly types (about 1 % of items):
- overheating:      temperature +7..12 °C (cooling problem)
- bearing_noise:    sound +8..14 dB (worn bearing / loose part)
- humidity_ingress: humidity +12..20 %RH (open gate, leaking coolant)
- decoupled:        temperature +3..5 °C while sound drops 3..5 dB
                    (each value looks plausible on its own; only the
                    combination is wrong — a multivariate anomaly)

Scenarios for the live demo (not anomalies of single items):
- env_shift:  the hall becomes 6 °C warmer (season / HVAC change) -> data drift
- stuck:      one sensor freezes and repeats its last value -> data-quality issue
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

ANOMALY_TYPES = ("overheating", "bearing_noise", "humidity_ingress", "decoupled")


@dataclass
class GeneratorConfig:
    machines: tuple[str, ...] = ("M1", "M2", "M3")
    cycle_seconds: float = 20.0          # one item per machine every 20 s (simulated time)
    anomaly_rate: float = 0.01
    seed: int = 42
    start: datetime = field(default_factory=lambda: datetime(2026, 11, 1, tzinfo=timezone.utc))


class SensorGenerator:
    """Stateful generator: call next_reading() for a stream, or dataset() for history."""

    def __init__(self, cfg: GeneratorConfig | None = None):
        self.cfg = cfg or GeneratorConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.t = self.cfg.start
        self.counter = 0
        self._machine_idx = 0
        self._variant = {m: 0 for m in self.cfg.machines}
        self._variant_left = {m: int(self.rng.integers(30, 120)) for m in self.cfg.machines}
        # scenario switches (used by the live simulator)
        self.env_shift_c = 0.0
        self.stuck_sensor: str | None = None
        self._stuck_value: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------ normal
    def _ambient(self, t: datetime) -> float:
        seconds = t.hour * 3600 + t.minute * 60 + t.second
        return 24.0 + 3.0 * math.sin(2 * math.pi * (seconds / 86400.0 - 0.25)) + self.env_shift_c

    def _normal_values(self, machine: str, t: datetime) -> dict[str, float]:
        amb = self._ambient(t)
        heavy = self._variant[machine]
        offset = {"M1": 0.0, "M2": 0.8, "M3": -0.6}.get(machine, 0.0)
        temp = 60.0 + offset + 0.6 * (amb - 24.0) + 4.0 * heavy + self.rng.normal(0, 1.2)
        hum = 45.0 - 0.8 * (amb - 24.0) + self.rng.normal(0, 2.0)
        sound = 75.0 + 4.0 * heavy + 0.5 * (temp - (60.0 + offset + 0.6 * (amb - 24.0) + 4.0 * heavy)) \
            + self.rng.normal(0, 1.4)
        return {"temperature": temp, "humidity": hum, "sound": sound}

    def _advance_variant(self, machine: str) -> None:
        self._variant_left[machine] -= 1
        if self._variant_left[machine] <= 0:
            self._variant[machine] = 1 - self._variant[machine]
            self._variant_left[machine] = int(self.rng.integers(30, 120))

    # --------------------------------------------------------------- anomalies
    def _inject(self, values: dict[str, float], kind: str | None = None) -> str:
        kind = kind or str(self.rng.choice(ANOMALY_TYPES))
        u = self.rng.uniform
        if kind == "overheating":
            values["temperature"] += u(7, 12)
            values["sound"] += u(1, 3)
        elif kind == "bearing_noise":
            values["sound"] += u(8, 14)
        elif kind == "humidity_ingress":
            values["humidity"] += u(12, 20)
        elif kind == "decoupled":
            values["temperature"] += u(3, 5)
            values["sound"] -= u(3, 5)
        return kind

    # ------------------------------------------------------------------ public
    def next_reading(self, force_anomaly: str | None = None) -> dict:
        machine = self.cfg.machines[self._machine_idx]
        self._machine_idx = (self._machine_idx + 1) % len(self.cfg.machines)
        if self._machine_idx == 0:
            self.t += timedelta(seconds=self.cfg.cycle_seconds)
        self.counter += 1

        values = self._normal_values(machine, self.t)
        label = "normal"
        if force_anomaly in ANOMALY_TYPES or self.rng.random() < self.cfg.anomaly_rate:
            label = self._inject(values, force_anomaly if force_anomaly in ANOMALY_TYPES else None)

        if self.stuck_sensor:
            key = (machine, self.stuck_sensor)
            self._stuck_value.setdefault(key, round(values[self.stuck_sensor], 2))
            values[self.stuck_sensor] = self._stuck_value[key]
        else:
            self._stuck_value.clear()

        self._advance_variant(machine)
        return {
            "machine_id": machine,
            "item_id": f"{machine}-{self.counter:08d}",
            "timestamp": self.t.isoformat().replace("+00:00", "Z"),
            "temperature": round(values["temperature"], 2),
            "humidity": round(values["humidity"], 2),
            "sound": round(values["sound"], 2),
            "label": label,
        }

    def dataset(self, days: float) -> pd.DataFrame:
        n = int(days * 86400 / self.cfg.cycle_seconds) * len(self.cfg.machines)
        rows = [self.next_reading() for _ in range(n)]
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["is_anomaly"] = (df["label"] != "normal").astype(int)
        return df
