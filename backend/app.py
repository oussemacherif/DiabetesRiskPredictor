from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "ml_model" / "artifacts" / "model.joblib"
FRONTEND_ROOT = ROOT / "frontend"
FRONTEND_DIST = FRONTEND_ROOT / "dist"
FEATURES = [
    "HighBP", "HighChol", "BMI", "Smoker", "PhysActivity",
    "HeartDiseaseorAttack", "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Age",
]
LABELS = {0: "No diabetes indicator", 1: "Prediabetes or diabetes indicator"}
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
app = Flask(__name__, static_folder=str(FRONTEND_ROOT / "static"), template_folder=str(FRONTEND_ROOT / "templates"))


@app.get("/")
def home():
    if (FRONTEND_DIST / "index.html").exists():
        return send_from_directory(FRONTEND_DIST, "index.html")
    return render_template("index.html", features=FEATURES)


@app.get("/assets/<path:filename>")
def frontend_assets(filename):
    return send_from_directory(FRONTEND_DIST / "assets", filename)


@app.get("/manus-routes.json")
def route_manifest():
    return send_from_directory(FRONTEND_ROOT / "public", "manus-routes.json")


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "features": FEATURES,
        "task": "binary classification",
        "classes": LABELS,
    })


@app.post("/api/predict")
def predict():
    if model is None:
        return jsonify({"error": "Model not found. Run python ml_model/train.py first."}), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    missing = [name for name in FEATURES if name not in payload]
    if missing:
        return jsonify({"error": "Missing feature(s).", "missing": missing}), 400
    try:
        values = [float(payload[name]) for name in FEATURES]
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite value")
    except (TypeError, ValueError):
        return jsonify({"error": "All features must be finite numeric values."}), 400

    row = pd.DataFrame([values], columns=pd.Index(FEATURES))
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])
    return jsonify({
        "prediction": prediction,
        "label": LABELS[prediction],
        "probability": round(probability, 4),
        "model": "Balanced logistic regression",
        "target": "Diabetes_binary",
    })


@app.get("/<path:filename>")
def frontend_fallback(filename):
    if FRONTEND_DIST.exists() and not filename.startswith("api/"):
        candidate = FRONTEND_DIST / filename
        if candidate.is_file():
            return send_from_directory(FRONTEND_DIST, filename)
        return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify({"error": "Not found"}), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000, debug=False)
