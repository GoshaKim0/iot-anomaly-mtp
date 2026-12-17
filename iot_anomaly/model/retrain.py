"""Retrain on recent production data and (optionally) promote the new version.

Used when the drift monitor reports a lasting change of the inputs (e.g. new
season, new hall ventilation). Labels are not available in production, so the
threshold is calibrated to flag the same share of training data as the active
model did (`train_alarm_share` in its metadata).

    python -m iot_anomaly.model.retrain --window 1800            # train candidate, compare, do not promote
    python -m iot_anomaly.model.retrain --window 1800 --promote  # ... and make it live
    python -m iot_anomaly.model.retrain --rollback v1            # switch back

All readings of the window are used. An earlier version left out the readings
the active model had flagged, but under drift the active model flags many
normal readings (the warm part of the day), so the new model learned a
truncated distribution and raised more false alarms (DECISIONS D-21). The
robust covariance estimate (MinCovDet) already ignores the ~1 % real faults.
A human decides about promotion: drift can also mean machine wear, which must
not be "learned away" (see README, limitations).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ..processor import storage
from ..schema import FEATURES
from . import registry
from .build import build_model


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.environ.get("DB_PATH", "data/stream.db"))
    ap.add_argument("--window", type=int, default=1800, help="number of most recent readings to learn from")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--rollback", metavar="VERSION")
    args = ap.parse_args(argv)

    if args.rollback:
        registry.promote(args.rollback)
        print(f"rolled back: {args.rollback} is active")
        return {"active": args.rollback}

    active = registry.load()
    con = storage.connect(args.db, readonly=True)
    rows = con.execute(
        "SELECT temperature, humidity, sound, is_anomaly FROM readings ORDER BY id DESC LIMIT ?", (args.window,)
    ).fetchall()
    if len(rows) < 500:
        raise SystemExit(f"only {len(rows)} readings in the window, need at least 500")
    data = np.array([tuple(r) for r in rows], dtype=float)
    X_recent, flagged = data[:, :3], data[:, 3].astype(bool)
    X_train = X_recent

    candidate = build_model(
        active.metadata["detector"], X_train, alarm_quantile=active.metadata["train_alarm_share"],
        metadata={"data": {"source": "production window from stream.db", "rows_used": int(len(X_train)),
                           "rows_flagged_by_parent": int(flagged.sum())},
                  "parent_version": active.metadata.get("version"),
                  "threshold_rule": "same alarm share on training data as parent version (label-free)"},
    )
    old_rate = float(np.mean([p["is_anomaly"] for p in active.predict(X_recent)]))
    new_rate = float(np.mean([p["is_anomaly"] for p in candidate.predict(X_recent)]))
    version = registry.save(candidate)
    summary = {
        "candidate": version,
        "parent": active.metadata.get("version"),
        "window": len(X_recent),
        "alarm_rate_on_window": {"parent": round(old_rate, 4), "candidate": round(new_rate, 4)},
        "train_means": {f: round(float(X_train[:, j].mean()), 2) for j, f in enumerate(FEATURES)},
        "promoted": False,
    }
    if args.promote:
        registry.promote(version)
        summary["promoted"] = True
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
