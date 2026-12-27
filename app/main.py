import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from .diagnostics import build_diagnostics, load_records
from .inference import (
    CLASS_NAMES,
    MODEL_SPECS,
    InferenceError,
    ShipClassifier,
    display_copy,
    load_image,
    to_data_url,
)

APP_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("ship_classifier")

CLASS_INFO = [
    {"name": "Cargo", "text": "Freight vessels such as container ships and general cargo carriers."},
    {"name": "Military", "text": "Naval vessels, including warships and aircraft carriers."},
    {"name": "Carrier", "text": "Vehicle carriers (car carriers) with tall, boxy hulls. In this dataset the name does not mean aircraft carrier."},
    {"name": "Cruise", "text": "Passenger cruise ships with several decks."},
    {"name": "Tankers", "text": "Tankers that transport liquid cargo such as oil and chemicals."},
]


class Counters:
    def __init__(self):
        self.lock = threading.Lock()
        self.values = {"predictions": 0, "rejected": 0, "failed": 0}
        self.started = time.time()

    def add(self, key):
        with self.lock:
            self.values[key] += 1

    def snapshot(self):
        with self.lock:
            return {**self.values, "uptime_seconds": int(time.time() - self.started)}


def log_event(level, event, **fields):
    logger.log(level, json.dumps({"event": event, **fields}))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def create_app(models_dir=None):
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

    models_dir = Path(models_dir or os.environ.get("MODELS_DIR", APP_DIR.parent / "models"))
    classifier = ShipClassifier(models_dir)
    counters = Counters()

    results = read_json(APP_DIR / "data" / "results.json")
    history = read_json(APP_DIR / "data" / "training_history.json")
    records = load_records(APP_DIR / "data" / "test_predictions.csv", APP_DIR / "static" / "errors")
    diagnostics = build_diagnostics(records) if records else None

    def error(message, status, reference=None):
        body = {"error": message}
        if reference:
            body["reference"] = reference
        return jsonify(body), status

    def wants_json():
        return request.path.startswith(("/api/", "/predict"))

    @app.get("/")
    def index():
        return render_template("index.html", page="classify", classes=CLASS_INFO, models=MODEL_SPECS, data=results)

    @app.get("/performance")
    def performance():
        return render_template("performance.html", page="performance", data=results, history=history)

    @app.get("/errors")
    def errors():
        return render_template("errors.html", page="errors", class_names=CLASS_NAMES)

    @app.get("/api/errors")
    def api_errors():
        if diagnostics is None:
            return jsonify({
                "available": False,
                "reason": "test_predictions.csv was not found in app/data. Run notebook 04 and copy its output.",
            })
        return jsonify({"available": True, "diagnostics": diagnostics, "records": records})

    @app.get("/health")
    def health():
        return jsonify({
            "status": "ok",
            "models": list(MODEL_SPECS),
            "error_analysis": diagnostics is not None,
            "training_history": history is not None,
            **counters.snapshot(),
        })

    @app.post("/predict")
    def predict():
        upload = request.files.get("image")
        choice = request.form.get("model", "mobilenet_v2")

        if upload is None or not upload.filename:
            counters.add("rejected")
            return error("No image was uploaded.", 400)

        names = list(MODEL_SPECS) if choice == "both" else [choice]
        if any(name not in MODEL_SPECS for name in names):
            counters.add("rejected")
            return error("Unknown model selection.", 400)

        try:
            image = load_image(upload.read())
        except InferenceError as exc:
            counters.add("rejected")
            log_event(logging.WARNING, "upload_rejected", reason=str(exc))
            return error(str(exc), 400)

        try:
            preview = display_copy(image)
            payload = {
                "image": to_data_url(preview),
                "results": [classifier.predict(image, preview, name) for name in names],
            }
        except Exception as exc:
            reference = uuid.uuid4().hex[:8].upper()
            counters.add("failed")
            logger.error(
                json.dumps({"event": "prediction_failed", "reference": reference,
                            "models": names, "error_type": type(exc).__name__}),
                exc_info=True,
            )
            return error("The prediction could not be completed.", 500, reference)

        counters.add("predictions")
        return jsonify(payload)

    @app.errorhandler(404)
    def not_found(_):
        if wants_json():
            return error("The requested resource was not found.", 404)
        return render_template("error.html", page="", code=404, title="Page not found",
                               message="The page you are looking for does not exist."), 404

    @app.errorhandler(413)
    def too_large(_):
        return error("The image is larger than 8 MB.", 413)

    @app.errorhandler(500)
    def server_error(_):
        reference = uuid.uuid4().hex[:8].upper()
        logger.error(json.dumps({"event": "unhandled_error", "reference": reference}), exc_info=True)
        if wants_json():
            return error("An unexpected error occurred.", 500, reference)
        return render_template("error.html", page="", code=500, title="Something failed on our side",
                               message=f"The request could not be completed. Reference {reference}."), 500

    @app.after_request
    def secure(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.path in ("/predict", "/health") or request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app


app = create_app()
