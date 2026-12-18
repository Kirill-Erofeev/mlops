import sqlite3
from contextlib import closing

from service.app import create_app
from service.history import record, summary


def test_history_survives_restart(tmp_path):
    db = tmp_path / "events.db"
    config = {"HISTORY_DB": db, "MODEL_NAME": "baseline_const", "API_TOKEN": "", "TESTING": True}
    client = create_app(config).test_client()
    assert "Выполнить первый расчёт" in client.get("/dashboard").text
    fields = dict(area=75, rooms=4, floor=8, total_floors=8)
    assert client.post("/api/numbers", json=fields).status_code == 200
    assert client.post("/api/numbers", json={"unexpected": "ignored"}).status_code == 400
    dashboard = create_app(config).test_client().get("/dashboard")
    assert "10 000 000 ₽" in dashboard.text and "8 из 8" in dashboard.text
    assert "Некорректный ввод" in dashboard.text and "ignored" not in dashboard.text
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute(
            "SELECT rooms, price, status FROM predictions ORDER BY id"
        ).fetchall() == [(4, 10000000, 200), (None, None, 400)]


def test_stats_are_bounded(tmp_path):
    path = tmp_path / "events.db"
    for i in range(101):
        record(path, {}, "test", None, 500 if i == 100 else 400, i)
    result = summary(path, tmp_path / "missing.json")
    assert len(result["rows"]) == 100
    assert result["invalid"] == 99
    assert result["errors"] == 1
    assert result["p95"] == 95
