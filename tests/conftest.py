import pytest

from iot_anomaly.generator import SensorGenerator
from iot_anomaly.model import registry
from iot_anomaly.model.build import build_model
from iot_anomaly.schema import FEATURES


@pytest.fixture(scope="session")
def history():
    return SensorGenerator().dataset(days=1.5)


@pytest.fixture(scope="session")
def X_train(history):
    return history[list(FEATURES)].to_numpy(dtype=float)


@pytest.fixture()
def model_registry(tmp_path, monkeypatch, X_train):
    monkeypatch.setenv("MODEL_REGISTRY", str(tmp_path))
    model = build_model("mahalanobis", X_train, alarm_quantile=0.01)
    v = registry.save(model)
    registry.promote(v)
    return tmp_path
