import json

from iot_anomaly.processor import main as proc_main


class FakeResponse:
    status_code = 200

    def __init__(self, n):
        self._n = n

    def json(self):
        return {"model_version": "v1", "predictions": [
            {"anomaly_score": 0.9 if i == 0 else 0.1, "is_anomaly": i == 0, "main_driver": "sound", "driver_z": 5.0}
            for i in range(self._n)]}


def test_processor_stores_scores_and_quarantines_bad_messages(tmp_path, monkeypatch):
    p = proc_main.Processor(db_path=str(tmp_path / "s.db"), api_url="http://x")
    monkeypatch.setattr(p.session, "post", lambda url, json, timeout: FakeResponse(len(json["readings"])))
    msgs = [json.dumps({"machine_id": "M1", "item_id": f"i{i}", "timestamp": "2026-12-01T10:00:00Z",
                        "temperature": 60 + i, "humidity": 45 + i, "sound": 76 + i, "label": "normal"}).encode()
            for i in range(3)]
    msgs.append(b'{"machine_id": "M2", "temperature": "n/a"}')
    p.process(msgs)
    assert p.db.execute("SELECT COUNT(*) FROM readings").fetchone()[0] == 3
    assert p.db.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 1
    assert p.db.execute("SELECT kind FROM quality_issues").fetchone()[0] == "invalid_message"


def test_processor_retries_until_model_service_answers(tmp_path, monkeypatch):
    p = proc_main.Processor(db_path=str(tmp_path / "s.db"), api_url="http://x")
    calls = {"n": 0}

    def flaky(url, json, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise proc_main.requests.ConnectionError("down")
        return FakeResponse(len(json["readings"]))

    monkeypatch.setattr(p.session, "post", flaky)
    monkeypatch.setattr(proc_main.time, "sleep", lambda s: None)
    msg = json.dumps({"machine_id": "M1", "item_id": "a", "timestamp": "2026-12-01T10:00:00Z",
                      "temperature": 60, "humidity": 45, "sound": 76}).encode()
    p.process([msg])
    assert calls["n"] == 3
    assert p.db.execute("SELECT COUNT(*) FROM readings").fetchone()[0] == 1
