import argparse
import hmac
import math
import os
from pathlib import Path

from dotenv import dotenv_values
from flask import Flask, render_template, request

from service.predict import build_features, get_predictor, validate

ROOT = Path(__file__).resolve().parents[1]


def create_app(config=None):
    app = Flask(__name__)
    settings = {**dotenv_values(ROOT / ".env"), **os.environ}
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=16_384,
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

    @app.post("/api/numbers")
    def numbers():
        try:
            fields = validate(request.get_json(silent=True))
        except ValueError as exc:
            return {"status": "error", "data": str(exc)}, 400
        raw = float(predict([build_features(**fields)])[0])
        if not math.isfinite(raw) or raw < 1:
            return {"status": "error", "data": "Модель не может оценить эту квартиру."}, 422
        return {"status": "success", "data": round(raw)}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сервис оценки квартир")
    parser.add_argument("-m", "--model", choices=["auto", "trained", "baseline_const"])
    parser.add_argument("--port", type=int, default=5500)
    args = parser.parse_args()
    create_app({"MODEL_NAME": args.model} if args.model else {}).run(
        host="127.0.0.1", port=args.port
    )
