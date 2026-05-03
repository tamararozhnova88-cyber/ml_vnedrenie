from __future__ import annotations

import json
import logging
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, request

from app.model_handler import FEATURE_COLUMNS, load_feature_example, load_model, preprocess_input

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
AB_TEST_MODE = os.getenv("AB_TEST_MODE", "false").lower() == "true"

app = Flask(__name__)

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    filename=LOG_DIR / "api_requests.jsonl",
    level=logging.INFO,
    format="%(message)s",
)

models = {
    "v1": load_model(BASE_DIR / "models" / "model_v1.joblib"),
    "v2": load_model(BASE_DIR / "models" / "model_v2.joblib") if (BASE_DIR / "models" / "model_v2.joblib").exists() else None,
}


def choose_model_version() -> str:
    """Choose model version for inference. Supports simple 50/50 A/B traffic split."""
    if AB_TEST_MODE and models.get("v2") is not None:
        return "v2" if random.random() < 0.5 else "v1"
    return MODEL_VERSION if MODEL_VERSION in models and models[MODEL_VERSION] is not None else "v1"


def write_json_log(payload: Dict[str, Any]) -> None:
    payload["timestamp"] = datetime.now(timezone.utc).isoformat()
    logging.info(json.dumps(payload, ensure_ascii=False))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_version": MODEL_VERSION, "ab_test_mode": AB_TEST_MODE}), 200


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not isinstance(data, dict):
            return jsonify({"error": "JSON body must be an object"}), 400

        version = choose_model_version()
        model = models[version]
        features = preprocess_input(data)
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])

        response = {
            "prediction": prediction,
            "probability": probability,
            "model_version": version,
        }
        write_json_log({"endpoint": "/predict", "request": data, "response": response})
        return jsonify(response), 200

    except Exception as exc:
        error_response = {"error": str(exc)}
        write_json_log({"endpoint": "/predict", "request": request.get_json(silent=True), "response": error_response})
        return jsonify(error_response), 400


@app.route("/schema", methods=["GET"])
def schema():
    return jsonify({"required_features": FEATURE_COLUMNS, "example": load_feature_example()}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
