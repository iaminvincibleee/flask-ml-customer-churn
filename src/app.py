"""Flask API for synthetic-data churn risk estimates."""

import os
from pathlib import Path

from flask import Flask, jsonify, request

from .model import FEATURE_COUNT, train_model

app = Flask(__name__)
ENVIRONMENT = os.getenv("APP_ENV", "dev")
MODEL, METRICS = train_model(ENVIRONMENT, Path("artifacts/churn-model.joblib"))


@app.get("/health")
def health():
    return jsonify({"status": "ok", "environment": ENVIRONMENT})


@app.get("/metrics")
def metrics():
    return jsonify(METRICS)


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("features"), list):
        return jsonify({"error": "Expected JSON object with a 'features' array"}), 400
    values = payload["features"]
    if len(values) != FEATURE_COUNT or any(
        isinstance(value, bool) or not isinstance(value, (int, float)) for value in values
    ):
        return jsonify({"error": f"features must contain exactly {FEATURE_COUNT} numbers"}), 400
    probability = float(MODEL.predict_proba([values])[0, 1])
    return jsonify({"churn_probability": probability, "model": "logistic-regression-demo"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")), debug=ENVIRONMENT == "dev")
