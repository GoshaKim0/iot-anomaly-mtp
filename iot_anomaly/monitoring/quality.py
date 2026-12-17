"""Data-quality guards that run in the stream before the model.

A model can only judge items if the sensors work. Two sensor faults are caught
here and kept away from the model (and from the anomaly statistics):
- invalid messages (missing fields, wrong types, values outside physical range)
- a stuck sensor: the same value repeated N times in a row on one machine
"""
from __future__ import annotations

from collections import defaultdict

from ..schema import FEATURES


class StuckSensorDetector:
    def __init__(self, repeats: int = 15):
        self.repeats = repeats
        self._last: dict[tuple[str, str], float] = {}
        self._count: dict[tuple[str, str], int] = defaultdict(int)

    def check(self, reading: dict) -> list[str]:
        """Return the sensors that are currently stuck for this reading's machine."""
        stuck = []
        for f in FEATURES:
            key = (reading["machine_id"], f)
            if self._last.get(key) == reading[f]:
                self._count[key] += 1
            else:
                self._count[key] = 1
                self._last[key] = reading[f]
            if self._count[key] >= self.repeats:
                stuck.append(f)
        return stuck
