"""Storage of scored readings, alerts, data-quality issues and drift checks (SQLite, WAL mode).

One writer (the stream processor), many readers (dashboard, retraining job).
In a larger plant this would be a time-series database (e.g. TimescaleDB);
the table layout stays the same.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT UNIQUE, machine_id TEXT, ts TEXT,
    temperature REAL, humidity REAL, sound REAL,
    anomaly_score REAL, is_anomaly INTEGER, main_driver TEXT, driver_z REAL,
    model_version TEXT, label TEXT, processed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_readings_ts ON readings(ts);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT, machine_id TEXT, ts TEXT, anomaly_score REAL,
    main_driver TEXT, driver_z REAL, model_version TEXT
);
CREATE TABLE IF NOT EXISTS quality_issues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT, machine_id TEXT, kind TEXT, detail TEXT, payload TEXT
);
CREATE TABLE IF NOT EXISTS drift_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    checked_at TEXT, model_version TEXT, window_size INTEGER,
    psi_temperature REAL, psi_humidity REAL, psi_sound REAL, status TEXT
);
CREATE TABLE IF NOT EXISTS processor_stats (
    key TEXT PRIMARY KEY, value REAL
);
"""


def connect(path: str | Path, readonly: bool = False) -> sqlite3.Connection:
    path = Path(path)
    if readonly:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False, timeout=5)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path, check_same_thread=False, timeout=5)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.executescript(SCHEMA)
    con.row_factory = sqlite3.Row
    return con
