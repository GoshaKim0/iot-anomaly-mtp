"""Numbers for the results slide from one run of tools/demo.sh.

    docker compose exec -T stream-processor python -c "import sqlite3; \
        sqlite3.connect('/app/data/stream.db').backup(sqlite3.connect('/app/data/snapshot.db'))"
    docker compose cp stream-processor:/app/data/snapshot.db /tmp/snapshot.db
    python tools/demo_report.py --db /tmp/snapshot.db --events reports/demo_events.log
Writes reports/demo_run.json.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timedelta


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def phase(con, start, end, version=None):
    q = "SELECT label, is_anomaly FROM readings WHERE processed_at >= ? AND processed_at < ?"
    args = [start.isoformat(), end.isoformat()]
    if version:
        q += " AND model_version = ?"
        args.append(version)
    rows = con.execute(q, args).fetchall()
    normal = [a for lab, a in rows if lab == "normal"]
    faulty = [a for lab, a in rows if lab not in ("normal", None)]
    return {
        "items": len(rows),
        "false_alarms_per_1000": round(1000 * sum(normal) / max(len(normal), 1), 1),
        "faulty_items": len(faulty),
        "recall": round(sum(faulty) / len(faulty), 3) if faulty else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--events", default="reports/demo_events.log")
    ap.add_argument("--out", default="reports/demo_run.json")
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    events = []
    for line in open(a.events):
        t, what = line.strip().split(" ", 1)
        events.append((ts(t), what))
    when = {what: t for t, what in events}
    t_start, t_drift = events[0][0], when["drift 6"]
    t_promoted = when["retrain promoted"]
    t_end = ts(con.execute("SELECT max(processed_at) FROM readings").fetchone()[0])

    first_alert = con.execute(
        "SELECT checked_at, psi_temperature, psi_humidity FROM drift_checks "
        "WHERE status = 'drift' AND checked_at >= ? ORDER BY checked_at LIMIT 1", (t_drift.isoformat(),)).fetchone()
    first_v2 = con.execute("SELECT min(processed_at) FROM readings WHERE model_version = 'v2'").fetchone()[0]

    # message loss: item ids are one global counter, so every number must arrive once
    ids = {r[0] for r in con.execute("SELECT item_id FROM readings")}
    for (payload,) in con.execute("SELECT payload FROM quality_issues"):
        try:
            ids.add(json.loads(payload)["item_id"])
        except (ValueError, KeyError, TypeError):
            pass  # malformed test messages carry no id
    numbers = sorted(int(i.split("-")[1]) for i in ids)
    upto = numbers[-1] - 100  # ignore the last messages still in flight
    expected = set(range(numbers[0], upto + 1))
    missing = len(expected - set(numbers))

    rep = {
        "baseline_v1": phase(con, t_start, t_drift, "v1"),
        "drift_v1": phase(con, t_drift + timedelta(seconds=10), t_promoted, "v1"),
        "after_retrain_v2": phase(con, ts(first_v2) + timedelta(seconds=10), t_end, "v2") if first_v2 else None,
        "seconds_from_drift_to_psi_alert": round((ts(first_alert[0]) - t_drift).total_seconds(), 1) if first_alert else None,
        "psi_at_alert": {"temperature": round(first_alert[1], 3), "humidity": round(first_alert[2], 3)} if first_alert else None,
        "seconds_from_promote_to_first_v2_score": round((ts(first_v2) - t_promoted).total_seconds(), 1) if first_v2 else None,
        "messages_checked": len(expected),
        "messages_lost": missing,
        "quality_issues": dict(con.execute("SELECT kind, count(*) FROM quality_issues GROUP BY kind").fetchall()),
    }
    print(json.dumps(rep, indent=2))
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
