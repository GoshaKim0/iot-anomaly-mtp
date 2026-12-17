import pytest

from iot_anomaly.api import app as api_module

R = {"machine_id": "M1", "item_id": "i1", "timestamp": "2026-12-01T10:00:00Z",
     "temperature": 61.0, "humidity": 45.0, "sound": 76.0}


@pytest.fixture()
def client(model_registry, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    api_module.holder.__init__()
    return api_module.app.test_client()


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok", "model_version": "v1"}


def test_single_prediction(client):
    body = client.post("/v1/predict", json=R).get_json()
    assert 0 <= body["anomaly_score"] <= 1
    assert body["model_version"] == "v1" and body["item_id"] == "i1"


def test_batch_prediction(client):
    hot = {**R, "item_id": "i2", "temperature": 85.0}
    body = client.post("/v1/predict", json={"readings": [R, hot]}).get_json()
    assert [p["is_anomaly"] for p in body["predictions"]] == [False, True]


def test_invalid_reading_gives_422(client):
    r = client.post("/v1/predict", json={**R, "humidity": "wet"})
    assert r.status_code == 422
    assert r.get_json()["details"][0]["index"] == 0


def test_api_key_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.post("/v1/predict", json=R).status_code == 401
    assert client.post("/v1/predict", json=R, headers={"X-API-Key": "secret"}).status_code == 200


def test_metrics_endpoint(client):
    client.post("/v1/predict", json=R)
    assert b"api_readings_scored_total" in client.get("/metrics").data
