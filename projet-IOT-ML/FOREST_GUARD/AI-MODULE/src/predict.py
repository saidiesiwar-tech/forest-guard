"""
FOREST GUARD - prediction from sensor values.

Usage in Python:
    from src.predict import predict_fire_risk
    predict_fire_risk(temperature=36, rh=30, ws=20, rain=0.0)

Command line (from the FOREST_GUARD folder):
    python -m src.predict 36 30 20 0
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "forest_fire_model.pkl"
INFO_PATH = MODELS_DIR / "model_info.json"

_model = None
_info = None


def _load():
    """Load model + metadata once (cached)."""
    global _model, _info
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        _info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
    return _model, _info


def predict_fire_risk(temperature: float, rh: float, ws: float, rain: float) -> dict:
    """Predict fire risk from the 4 sensor values.

    Returns a dict ready for the dashboard / MQTT alert:
        {"prediction": "fire" | "not fire", "probability": 0.87, "risk_level": "high", ...}
    """
    model, info = _load()
    features = info["features"]            # ['Temperature', 'RH', 'Ws', 'Rain']
    threshold = info["threshold"]

    row = pd.DataFrame([{"Temperature": temperature, "RH": rh, "Ws": ws, "Rain": rain}])[features]
    proba = float(model.predict_proba(row)[0, 1])

    if proba >= threshold:
        level = "high"
    elif proba >= threshold / 2:
        level = "medium"
    else:
        level = "low"

    return {
        "prediction": "fire" if proba >= threshold else "not fire",
        "probability": round(proba, 3),
        "risk_level": level,
        "threshold": threshold,
    }


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python -m src.predict <temperature> <rh> <ws> <rain>")
        sys.exit(1)
    t, rh, ws, rain = map(float, sys.argv[1:])
    print(predict_fire_risk(t, rh, ws, rain))
