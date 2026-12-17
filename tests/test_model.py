import numpy as np

from iot_anomaly.generator import ANOMALY_TYPES, SensorGenerator
from iot_anomaly.model import registry
from iot_anomaly.model.build import build_model
from iot_anomaly.model.train import choose_threshold, evaluate


def test_generator_is_reproducible():
    a = SensorGenerator().dataset(0.05)
    b = SensorGenerator().dataset(0.05)
    assert a.equals(b)


def test_anomaly_share_close_to_config(history):
    assert 0.005 < history["is_anomaly"].mean() < 0.02
    assert set(history["label"]) >= {"normal", *ANOMALY_TYPES}


def test_model_separates_obvious_anomalies(X_train):
    model = build_model("mahalanobis", X_train, alarm_quantile=0.01)
    normal = model.predict([[61.0, 45.0, 76.0]])[0]
    hot = model.predict([[80.0, 45.0, 78.0]])[0]
    assert not normal["is_anomaly"] and normal["anomaly_score"] < 0.5
    assert hot["is_anomaly"] and hot["anomaly_score"] > 0.5
    assert hot["main_driver"] == "temperature"


def test_threshold_respects_false_alarm_budget():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(5000), np.ones(50)]
    s = np.r_[rng.normal(0, 1, 5000), rng.normal(5, 1, 50)]
    thr = choose_threshold(y, s)
    m = evaluate(y, s, thr)
    assert m["false_alarms_per_1000"] <= 10
    assert m["recall"] > 0.8


def test_registry_promote_and_rollback(model_registry, X_train):
    v2 = registry.save(build_model("zscore", X_train, alarm_quantile=0.01))
    registry.promote(v2)
    assert registry.current_version() == "v2"
    registry.promote("v1")
    assert registry.load().metadata["version"] == "v1"
