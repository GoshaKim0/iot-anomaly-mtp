"""Assemble a deployable AnomalyModel from training data."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from ..monitoring.drift import reference_bins
from ..schema import FEATURES
from .artifact import AnomalyModel
from .detectors import DETECTORS


def build_model(detector_name: str, X_train: np.ndarray, threshold: float | None = None,
                alarm_quantile: float | None = None, metadata: dict | None = None) -> AnomalyModel:
    """Fit a detector and wrap it with threshold, explanation stats and drift reference.

    Exactly one of `threshold` (raw score, e.g. tuned on labelled validation data)
    or `alarm_quantile` (share of training data that should be flagged, used for
    label-free retraining) must be given.
    """
    det = DETECTORS[detector_name]().fit(X_train)
    train_scores = det.score(X_train)
    if threshold is None:
        if alarm_quantile is None:
            raise ValueError("give threshold or alarm_quantile")
        threshold = float(np.quantile(train_scores, 1.0 - alarm_quantile))
    flagged_share = float((train_scores >= threshold).mean())
    bins, freqs = {}, {}
    for j, f in enumerate(FEATURES):
        bins[f], freqs[f] = reference_bins(X_train[:, j])
    meta = {
        "detector": detector_name,
        "features": list(FEATURES),
        "threshold_raw": round(float(threshold), 6),
        "train_alarm_share": round(flagged_share, 6),
        "n_train": int(len(X_train)),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_stats": {
            f: {"mean": round(float(X_train[:, j].mean()), 3), "std": round(float(X_train[:, j].std(ddof=1)), 3)}
            for j, f in enumerate(FEATURES)
        },
    }
    meta.update(metadata or {})
    return AnomalyModel(
        detector=det,
        threshold=float(threshold),
        scale=float(np.std(train_scores)) or 1.0,
        mean=X_train.mean(axis=0),
        std=X_train.std(axis=0, ddof=1),
        reference_bins=bins,
        reference_freq=freqs,
        metadata=meta,
    )
