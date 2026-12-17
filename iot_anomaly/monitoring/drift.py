"""Input drift monitoring with the Population Stability Index (PSI).

PSI = sum_i (a_i - e_i) * ln(a_i / e_i), where e_i is the share of the training
(reference) data in bin i and a_i the share of the recent window in the same
bin. Bins are the training deciles, stored with every model version.
Rule of thumb used here: < 0.10 stable, 0.10-0.25 watch, >= 0.25 drift (du Pisanie & Visagie, 2020, p. 23).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-4
WATCH, ALERT = 0.10, 0.25


def reference_bins(x: np.ndarray, n_bins: int = 10) -> tuple[list[float], list[float]]:
    """Inner bin edges at training quantiles, and the training share per bin."""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(x, qs))
    freq = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x)
    return edges.tolist(), freq.tolist()


def psi(window: np.ndarray, edges: list[float], ref_freq: list[float]) -> float:
    window = np.asarray(window, dtype=float)
    if window.size == 0:
        return 0.0
    counts = np.bincount(np.searchsorted(np.asarray(edges), window, side="right"), minlength=len(ref_freq))
    a = np.clip(counts / window.size, EPS, None)
    e = np.clip(np.asarray(ref_freq), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float) -> str:
    if value >= ALERT:
        return "drift"
    if value >= WATCH:
        return "watch"
    return "stable"
