"""The deployable model artefact: detector + threshold + explanation + reference data.

Everything the service needs travels together in one versioned object, so a
model version is self-describing (what it was trained on, which threshold it
uses, and which input distribution counts as "normal" for drift monitoring).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..schema import FEATURES


@dataclass
class AnomalyModel:
    detector: object
    threshold: float                 # raw score at which an item is flagged
    scale: float                     # spread of raw scores, used to squash to 0..1
    mean: np.ndarray                 # per-feature training mean (for explanations)
    std: np.ndarray                  # per-feature training std
    reference_bins: dict             # feature -> bin edges (training deciles) for PSI
    reference_freq: dict             # feature -> share of training data per bin
    metadata: dict = field(default_factory=dict)

    def predict(self, X: np.ndarray) -> list[dict]:
        """Score a batch of readings, shape (n, 3) in FEATURES order."""
        X = np.asarray(X, dtype=float).reshape(-1, len(FEATURES))
        raw = self.detector.score(X)
        # logistic squashing: raw == threshold -> 0.5; easier to read on the shop floor
        score = 1.0 / (1.0 + np.exp(-(raw - self.threshold) / self.scale))
        z = (X - self.mean) / self.std
        out = []
        for i in range(len(X)):
            j = int(np.argmax(np.abs(z[i])))
            out.append(
                {
                    "anomaly_score": round(float(score[i]), 4),
                    "is_anomaly": bool(raw[i] >= self.threshold),
                    "raw_score": round(float(raw[i]), 4),
                    "main_driver": FEATURES[j],
                    "driver_z": round(float(z[i, j]), 2),
                }
            )
        return out
