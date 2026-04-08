import sys
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict
import pandas as pd

# allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import predict_proba  # noqa: E402


app = FastAPI(title="Churn Prediction API", version="1.0.0")


class PredictRequest(BaseModel):
    # accept any subset of fields (we’ll fill missing with NaN in inference)
    model_config = ConfigDict(extra="allow")
    data: Dict[str, Any]


class PredictResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    threshold: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, threshold: float = 0.5):
    row = pd.DataFrame([req.data])
    proba = float(predict_proba(row)[0])
    pred = int(proba >= threshold)
    return PredictResponse(
        churn_probability=proba,
        churn_prediction=pred,
        threshold=threshold,
    )