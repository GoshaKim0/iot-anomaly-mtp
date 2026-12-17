"""Live decision-support dashboard for the shop floor (read-only on the stream DB).

Shows the last readings per sensor with anomalies in red, the anomaly score,
the alert feed with the main driver ("sound +6.1 sd"), the active model
version, input drift (PSI) and data-quality issues.
"""
from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

DB_PATH = os.environ.get("DB_PATH", "data/stream.db")
app = Flask(__name__)


def q(sql: str, args: tuple = ()) -> list[dict]:
    if not Path(DB_PATH).exists():
        return []
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, args).fetchall()]
    except sqlite3.OperationalError:
        return []
    finally:
        con.close()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/recent")
def recent():
    limit = min(int(request.args.get("limit", 240)), 2000)
    rows = q("SELECT id, ts, machine_id, temperature, humidity, sound, anomaly_score, is_anomaly, main_driver,"
             " model_version FROM readings ORDER BY id DESC LIMIT ?", (limit,))
    return jsonify(list(reversed(rows)))


@app.get("/api/summary")
def summary():
    totals = q("SELECT COUNT(*) AS items, COALESCE(SUM(is_anomaly),0) AS alerts FROM readings")
    last = q("SELECT model_version FROM readings ORDER BY id DESC LIMIT 1")
    # live quality of the model against the simulator's ground truth (demo only; no labels in a real plant)
    window = q("SELECT is_anomaly, label FROM readings ORDER BY id DESC LIMIT 3000")
    tp = sum(1 for r in window if r["is_anomaly"] and r["label"] not in (None, "normal"))
    fp = sum(1 for r in window if r["is_anomaly"] and r["label"] == "normal")
    fn = sum(1 for r in window if not r["is_anomaly"] and r["label"] not in (None, "normal"))
    normals = sum(1 for r in window if r["label"] == "normal")
    stats = {r["key"]: r["value"] for r in q("SELECT key, value FROM processor_stats")}
    return jsonify(
        totals=totals[0] if totals else {"items": 0, "alerts": 0},
        model_version=last[0]["model_version"] if last else None,
        alerts=q("SELECT * FROM alerts ORDER BY id DESC LIMIT 8"),
        quality=q("SELECT ts, machine_id, kind, detail FROM quality_issues ORDER BY id DESC LIMIT 5"),
        quality_count=(q("SELECT COUNT(*) AS n FROM quality_issues") or [{"n": 0}])[0]["n"],
        drift=(q("SELECT * FROM drift_checks ORDER BY id DESC LIMIT 1") or [None])[0],
        live_eval={"precision": round(tp / (tp + fp), 3) if tp + fp else None,
                   "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                   "false_alarms_per_1000": round(fp / normals * 1000, 1) if normals else None,
                   "window": len(window)},
        processor_alive=bool(stats.get("updated") and time.time() - stats["updated"] < 10),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8050")))
