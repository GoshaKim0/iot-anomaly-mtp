import numpy as np

from iot_anomaly.monitoring.drift import psi, reference_bins, status
from iot_anomaly.monitoring.quality import StuckSensorDetector


def test_psi_stable_for_same_distribution():
    rng = np.random.default_rng(1)
    edges, freq = reference_bins(rng.normal(60, 2, 20000))
    assert status(psi(rng.normal(60, 2, 2000), edges, freq)) == "stable"


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    edges, freq = reference_bins(rng.normal(60, 2, 20000))
    assert status(psi(rng.normal(63, 2, 2000), edges, freq)) == "drift"


def test_stuck_sensor_detected_after_repeats():
    det = StuckSensorDetector(repeats=5)
    r = {"machine_id": "M1", "temperature": 60.0, "humidity": 45.0, "sound": 76.0}
    flags = []
    for i in range(6):
        flags = det.check({**r, "temperature": 60.0 + i * 0.1})  # temperature changes, humidity/sound stuck
    assert set(flags) == {"humidity", "sound"}
