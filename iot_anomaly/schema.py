"""Message contract shared by simulator, stream processor and model API.

One message = the sensor reading for one produced item.
"""
from __future__ import annotations

from datetime import datetime

FEATURES = ("temperature", "humidity", "sound")
UNITS = {"temperature": "°C", "humidity": "%RH", "sound": "dB(A)"}

# Physical plausibility ranges of the sensors (datasheet-style limits).
# Values outside these ranges are sensor faults, not production anomalies,
# so they are quarantined before they reach the model.
PHYSICAL_RANGE = {
    "temperature": (-20.0, 150.0),
    "humidity": (0.0, 100.0),
    "sound": (20.0, 140.0),
}

REQUIRED_FIELDS = ("machine_id", "item_id", "timestamp", *FEATURES)


class ValidationError(ValueError):
    """Raised when a reading does not follow the message contract."""


def validate_reading(obj: object) -> dict:
    """Validate one reading and return a clean copy.

    Raises ValidationError with a human-readable reason.
    """
    if not isinstance(obj, dict):
        raise ValidationError("reading must be a JSON object")
    missing = [f for f in REQUIRED_FIELDS if f not in obj]
    if missing:
        raise ValidationError(f"missing field(s): {', '.join(missing)}")
    clean: dict = {
        "machine_id": str(obj["machine_id"]),
        "item_id": str(obj["item_id"]),
    }
    ts = obj["timestamp"]
    try:
        datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError("timestamp must be ISO 8601") from exc
    clean["timestamp"] = str(ts)
    for f in FEATURES:
        v = obj[f]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValidationError(f"{f} must be a number")
        v = float(v)
        if v != v:  # NaN
            raise ValidationError(f"{f} is NaN")
        lo, hi = PHYSICAL_RANGE[f]
        if not lo <= v <= hi:
            raise ValidationError(f"{f}={v} outside physical range [{lo}, {hi}]")
        clean[f] = v
    return clean
