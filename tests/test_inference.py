import pandas as pd
from src.inference import predict_proba

def test_predict_proba_range():
    # Minimal payload (missing fields are okay; inference fills with NaN and imputes)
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