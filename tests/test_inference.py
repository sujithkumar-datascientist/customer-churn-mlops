from pathlib import Path
import pandas as pd
import pytest

from src.inference import predict_proba, get_project_root

def test_predict_proba_range():
    root = get_project_root()
    model_path = root / "models" / "best_model.joblib"
    preproc_path = root / "models" / "preprocessor.joblib"

    if not model_path.exists() or not preproc_path.exists():
        pytest.skip("Model artifacts not found (best_model.joblib / preprocessor.joblib).")

    row = pd.DataFrame([{
        "tenure": 12,
        "MonthlyCharges": 70.0,
        "TotalCharges": 840.0,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
        "TechSupport": "No",
    }])

    proba = float(predict_proba(row)[0])
    assert 0.0 <= proba <= 1.0