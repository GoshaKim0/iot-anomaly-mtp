import pytest

from iot_anomaly.schema import ValidationError, validate_reading

GOOD = {"machine_id": "M1", "item_id": "a", "timestamp": "2026-12-01T10:00:00Z",
        "temperature": 61.2, "humidity": 44.0, "sound": 76.5}


def test_valid_reading_passes():
    assert validate_reading(GOOD)["temperature"] == 61.2


@pytest.mark.parametrize("change, reason", [
    ({"temperature": "hot"}, "must be a number"),
    ({"humidity": 140.0}, "outside physical range"),
    ({"timestamp": "yesterday"}, "ISO 8601"),
    ({"sound": float("nan")}, "NaN"),
])
def test_invalid_readings_are_rejected(change, reason):
    with pytest.raises(ValidationError, match=reason):
        validate_reading({**GOOD, **change})


def test_missing_field():
    bad = dict(GOOD)
    bad.pop("sound")
    with pytest.raises(ValidationError, match="missing"):
        validate_reading(bad)
