"""Store only the numeric inputs of authorized estimation requests."""

import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY,
  ts TEXT DEFAULT (datetime('now', '+3 hours')),
  area REAL, rooms INTEGER, floor INTEGER, total_floors INTEGER,
  model TEXT NOT NULL, price INTEGER, status INTEGER NOT NULL, latency_ms REAL NOT NULL
)
"""


def record(path, fields, model, price, status, latency):
    with closing(sqlite3.connect(path, timeout=2)) as db:
        with db:
            db.execute(SCHEMA)
            db.execute(
                """INSERT INTO predictions
                   (area, rooms, floor, total_floors, model, price, status, latency_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    *(fields.get(k) for k in ("area", "rooms", "floor", "total_floors")),
                    model,
                    price,
                    status,
                    latency,
                ),
            )


def summary(path, metrics_path):
    """Report the latest 100 calls. p95 uses the nearest-rank definition."""
    rows = []
    if Path(path).exists():
        with closing(sqlite3.connect(path)) as db:
            db.execute(SCHEMA)
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 100").fetchall()
    latencies = sorted(r["latency_ms"] for r in rows)
    areas = [r["area"] for r in rows if r["area"] is not None]
    reference = None
    if metrics_path.exists():
        reference = json.loads(metrics_path.read_text(encoding="utf-8")).get("training_area_mean")
    return dict(
        rows=rows,
        successes=sum(r["status"] == 200 for r in rows),
        invalid=sum(400 <= r["status"] < 500 for r in rows),
        errors=sum(r["status"] >= 500 for r in rows) * 100 / len(rows) if rows else None,
        p95=latencies[math.ceil(0.95 * len(rows)) - 1] if rows else None,
        area=mean(areas) if areas else None,
        reference=reference,
    )
