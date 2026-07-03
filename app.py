"""
app.py
------
Flask backend that serves used-car price predictions from the
trained model (model/price_model.joblib).

Run:
    python3 app.py
Then POST to:
    http://localhost:5000/predict

Example request body:
{
  "brand": "Toyota",
  "model": "Corolla",
  "year": 2019,
  "mileage": 45000,
  "fuel_type": "Petrol",
  "transmission": "Manual",
  "owner_count": 1,
  "engine_size": 1.8
}
"""

import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request

MODEL_PATH = "model/price_model.joblib"

app = Flask(__name__)

_bundle = None


@app.after_request
def add_cors_headers(response):
    """Allow requests from a browser frontend on a different origin/port."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.route("/predict", methods=["OPTIONS"])
@app.route("/metadata", methods=["OPTIONS"])
def cors_preflight():
    return "", 204


def get_bundle():
    """Lazy-load the trained model bundle."""
    global _bundle
    if _bundle is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                f"Model file not found at {MODEL_PATH}. "
                "Run `python3 train_model.py` first."
            )
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


REQUIRED_FIELDS = [
    "brand", "model", "year", "mileage",
    "fuel_type", "transmission", "owner_count", "engine_size",
]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/metadata", methods=["GET"])
def metadata():
    """Returns known brands/models and category options, useful for
    populating dropdowns on a frontend."""
    bundle = get_bundle()
    return jsonify({
        "brands_models": bundle["brands_models"],
        "fuel_types": ["Petrol", "Diesel", "Electric", "Hybrid"],
        "transmissions": ["Manual", "Automatic"],
        "metrics": bundle["metrics"],
    })


@app.route("/predict", methods=["POST"])
def predict():
    bundle = get_bundle()
    pipeline = bundle["pipeline"]

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be JSON"}), 400

    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

    try:
        row = {
            "brand": str(payload["brand"]),
            "model": str(payload["model"]),
            "fuel_type": str(payload["fuel_type"]),
            "transmission": str(payload["transmission"]),
            "year": int(payload["year"]),
            "mileage": float(payload["mileage"]),
            "owner_count": int(payload["owner_count"]),
            "engine_size": float(payload["engine_size"]),
        }
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid field type: {e}"}), 400

    X = pd.DataFrame([row])
    predicted_price = float(pipeline.predict(X)[0])

    # Give a rough confidence interval using the forest's individual trees
    model = pipeline.named_steps["model"]
    preprocess = pipeline.named_steps["preprocess"]
    X_transformed = preprocess.transform(X)
    tree_preds = [tree.predict(X_transformed)[0] for tree in model.estimators_]
    lower = float(pd.Series(tree_preds).quantile(0.1))
    upper = float(pd.Series(tree_preds).quantile(0.9))

    return jsonify({
        "predicted_price": round(predicted_price, 2),
        "price_range_80pct": {
            "low": round(lower, 2),
            "high": round(upper, 2),
        },
        "input": row,
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
