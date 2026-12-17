"""Label-free retraining after a lasting change of the hall temperature."""
import numpy as np

from iot_anomaly.generator import GeneratorConfig, SensorGenerator
from iot_anomaly.model import registry, retrain
from iot_anomaly.processor import storage
from iot_anomaly.schema import FEATURES


def test_retrain_after_drift_lowers_false_alarms(model_registry, tmp_path):
    gen = SensorGenerator(GeneratorConfig(seed=3, cycle_seconds=432))
    gen.env_shift_c = 6.0
    rows = [gen.next_reading() for _ in range(1800 + 1800)]
    window, future = rows[:1800], rows[1800:]

    parent = registry.load()
    db = tmp_path / "stream.db"
    con = storage.connect(db)
    X_w = np.array([[r[f] for f in FEATURES] for r in window])
    for r, p in zip(window, parent.predict(X_w)):
        con.execute("INSERT INTO readings(item_id, temperature, humidity, sound, is_anomaly, label) VALUES (?,?,?,?,?,?)",
                    (r["item_id"], r["temperature"], r["humidity"], r["sound"], int(p["is_anomaly"]), r["label"]))
    con.commit()

    summary = retrain.main(["--db", str(db), "--window", "1800", "--promote"])
    assert summary["promoted"]
    child = registry.load()

    X_f = np.array([[r[f] for f in FEATURES] for r in future])
    normal = np.array([r["label"] == "normal" for r in future])

    def false_alarms(m):
        return np.mean([p["is_anomaly"] for p in m.predict(X_f[normal])])

    assert false_alarms(child) < false_alarms(parent) / 3
    assert false_alarms(child) < 0.02
