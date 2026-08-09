"""
Capstone: Deployed Model — Inference API

Serves the trained breast-cancer diagnosis classifier behind a REST API.

Endpoints:
  GET  /health           -> liveness check
  GET  /schema           -> expected feature names/order + model metrics
  POST /predict           -> single prediction
  POST /predict_batch     -> batch predictions

Run locally:
  uvicorn app:app --host 0.0.0.0 --port 8000

Example request (single):
  curl -X POST http://localhost:8000/predict \
       -H "Content-Type: application/json" \
       -d '{"features": {"mean radius": 14.2, ...all 30 features...}}'
"""
import json
from typing import Dict, List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Load model + schema once at startup
# ---------------------------------------------------------------------------
MODEL = joblib.load("model.joblib")

with open("feature_schema.json") as f:
    SCHEMA = json.load(f)
FEATURE_ORDER: List[str] = SCHEMA["feature_order"]
TARGET_NAMES: Dict[str, str] = SCHEMA["target_names"]

with open("metrics.json") as f:
    METRICS = json.load(f)

app = FastAPI(
    title="Breast Cancer Diagnosis Classifier API",
    description=(
        "Predicts whether a breast tumor is malignant or benign from 30 "
        "cell-nuclei measurements (Wisconsin Diagnostic Breast Cancer dataset). "
        "For demonstration/educational purposes only — NOT a medical device."
    ),
    version="1.0.0",
)


class PredictRequest(BaseModel):
    features: Dict[str, float] = Field(
        ..., description=f"Dict of {len(FEATURE_ORDER)} feature name -> value. "
                          f"See GET /schema for exact names/order."
    )


class PredictResponse(BaseModel):
    prediction: str
    prediction_label: int
    probability_malignant: float
    probability_benign: float


class BatchPredictRequest(BaseModel):
    instances: List[Dict[str, float]]


def _vectorize(features: Dict[str, float]) -> np.ndarray:
    missing = [f for f in FEATURE_ORDER if f not in features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing {len(missing)} required feature(s): {missing[:5]}"
                   f"{'...' if len(missing) > 5 else ''}",
        )
    extra = [f for f in features if f not in FEATURE_ORDER]
    if extra:
        raise HTTPException(
            status_code=422,
            detail=f"Unrecognized feature(s) not in schema: {extra}",
        )
    return np.array([[features[f] for f in FEATURE_ORDER]])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/schema")
def schema():
    return {
        "feature_order": FEATURE_ORDER,
        "num_features": len(FEATURE_ORDER),
        "target_names": TARGET_NAMES,
        "model_metrics_summary": {
            "selected_model": METRICS["selected_model"],
            "test_accuracy": METRICS["test_accuracy"],
            "test_roc_auc": METRICS["test_roc_auc"],
        },
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    x = _vectorize(req.features)
    proba = MODEL.predict_proba(x)[0]  # [P(malignant=0), P(benign=1)]
    label = int(np.argmax(proba))
    return PredictResponse(
        prediction=TARGET_NAMES[str(label)],
        prediction_label=label,
        probability_malignant=float(proba[0]),
        probability_benign=float(proba[1]),
    )


@app.post("/predict_batch")
def predict_batch(req: BatchPredictRequest):
    results = []
    for i, inst in enumerate(req.instances):
        x = _vectorize(inst)
        proba = MODEL.predict_proba(x)[0]
        label = int(np.argmax(proba))
        results.append({
            "index": i,
            "prediction": TARGET_NAMES[str(label)],
            "prediction_label": label,
            "probability_malignant": float(proba[0]),
            "probability_benign": float(proba[1]),
        })
    return {"results": results}
