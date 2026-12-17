"""Three deliberately simple anomaly detectors with the same interface.

Every detector is unsupervised: fit() sees only sensor values (no labels),
score() returns a raw anomaly score where higher means more unusual.
"""
from __future__ import annotations

import numpy as np
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest


class ZScoreDetector:
    """Baseline: largest absolute z-score over the three sensors."""

    name = "zscore"

    def fit(self, X: np.ndarray) -> "ZScoreDetector":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0, ddof=1)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.abs((X - self.mean_) / self.std_).max(axis=1)


class MahalanobisDetector:
    """Robust Mahalanobis distance: distance from the centre of normal data that
    respects the correlations between sensors. Mean and covariance come from the
    Minimum Covariance Determinant estimator (Rousseeuw & Van Driessen, 1999), so
    the unlabelled anomalies hidden in the training data do not distort them."""

    name = "mahalanobis"

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> "MahalanobisDetector":
        mcd = MinCovDet(random_state=self.random_state).fit(X)
        self.mean_ = mcd.location_
        self.inv_cov_ = np.linalg.pinv(mcd.covariance_)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        d = X - self.mean_
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.inv_cov_, d))


class IsolationForestDetector:
    """Isolation Forest (Liu et al., 2008): anomalies are isolated with fewer random splits."""

    name = "isolation_forest"

    def __init__(self, n_estimators: int = 200, random_state: int = 42):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=random_state)

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        self.model.fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(X)


DETECTORS = {
    "zscore": ZScoreDetector,
    "mahalanobis": MahalanobisDetector,
    "isolation_forest": IsolationForestDetector,
}
