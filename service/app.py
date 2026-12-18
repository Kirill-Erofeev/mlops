import argparse
import hmac
import math
import os
import sqlite3
import time
from pathlib import Path

from dotenv import dotenv_values
from flask import Flask, g, render_template, request

from service.history import record, summary
from service.llm_chat import ChatError, ask
from service.predict import build_features, get_predictor, validate

ROOT = Path(__file__).resolve().parents[1]


def create_app(config=None):
    app = Flask(__name__)
    settings = {**dotenv_values(ROOT / ".env"), **os.environ}
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=16_384,
        HISTORY_DB=ROOT / "history.db",
        LISTINGS_DB=ROOT / "features/listings.db",
        RAG_PROVIDER=settings.get("RAG_PROVIDER", "blockrun"),
        API_TOKEN=settings.get("API_TOKEN", ""),
        MODEL_NAME=settings.get("MODEL_NAME", "auto"),
    )
    app.config.update(config or {})
    model = app.config["MODEL_NAME"]
    if model == "auto":
        model = "trained" if (ROOT / "features/model.joblib").is_file() else "baseline_const"
        app.config["MODEL_NAME"] = model
    predict = get_predictor(model)

    @app.before_request
    def authorize():
        token = app.config["API_TOKEN"]
        if token and request.path.startswith("/api/"):
            header = request.headers.get("Authorization", "")
            if not hmac.compare_digest(header.encode(), f"Bearer {token}".encode()):
                return {"status": "error", "data": "Проверьте токен доступа."}, 401

    @app.get("/")
    def index():
        return render_template("index.html", model=model, auth=bool(app.config["API_TOKEN"]))

    @app.get("/dashboard")
    def dashboard():
        stats = summary(app.config["HISTORY_DB"], ROOT / "features/metrics.json")
        return render_template("dashboard.html", **stats)

    @app.get("/chat")
    def chat_page():
        return render_template(
            "chat.html",
            cloud=app.config["RAG_PROVIDER"] == "blockrun",
            auth=bool(app.config["API_TOKEN"]),
        )

    @app.post("/api/chat")
    def chat():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return {"error": "Ожидается объект JSON."}, 400
        # A caller must explicitly opt in to forwarding filtered housing facts.
        provider = app.config["RAG_PROVIDER"] if data.get("cloud") is True else "offline"
        try:
            return ask(data.get("question"), app.config["LISTINGS_DB"], provider=provider)
        except ChatError as exc:
            return {"error": str(exc)}, exc.status_code

    @app.after_request
    def log_estimate(response):
        if hasattr(g, "started"):
            latency = (time.perf_counter() - g.started) * 1000
            try:
                record(
                    app.config["HISTORY_DB"],
                    g.get("fields", {}),
                    model,
                    g.get("price"),
                    response.status_code,
                    latency,
                )
            except sqlite3.Error:
                app.logger.exception("Could not write prediction history")
        return response

    @app.post("/api/numbers")
    def numbers():
        g.started = time.perf_counter()
        try:
            g.fields = validate(request.get_json(silent=True))
        except ValueError as exc:
            return {"status": "error", "data": str(exc)}, 400
        raw = float(predict([build_features(**g.fields)])[0])
        if not math.isfinite(raw) or raw < 1:
            return {"status": "error", "data": "Модель не может оценить эту квартиру."}, 422
        g.price = round(raw)
        return {"status": "success", "data": g.price}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сервис оценки квартир")
    parser.add_argument("-m", "--model", choices=["auto", "trained", "baseline_const"])
    parser.add_argument("--port", type=int, default=5500)
    args = parser.parse_args()
    create_app({"MODEL_NAME": args.model} if args.model else {}).run(
        host="127.0.0.1", port=args.port
    )
