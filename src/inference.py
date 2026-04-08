from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import joblib


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "tenure" in df.columns:
        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["0-1y", "1-2y", "2-4y", "4-6y"],
        ).astype(str)

    if "InternetService" in df.columns:
        df["has_internet"] = (df["InternetService"] != "No").astype(int)

    yes_no_service_cols = [
        "PhoneService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    existing = [c for c in yes_no_service_cols if c in df.columns]
    if existing:
        df["total_services"] = (df[existing] == "Yes").sum(axis=1)

    if "MonthlyCharges" in df.columns and "TotalCharges" in df.columns:
        df["charge_ratio"] = df["TotalCharges"] / (df["MonthlyCharges"].replace(0, np.nan))
        df["charge_ratio"] = df["charge_ratio"].replace([np.inf, -np.inf], np.nan)

    return df


def load_artifacts():
    root = get_project_root()
    model = joblib.load(root / "models" / "best_model.joblib")
    preprocessor = joblib.load(root / "models" / "preprocessor.joblib")
    return model, preprocessor


def predict_proba(raw_df: pd.DataFrame) -> np.ndarray:
    model, preprocessor = load_artifacts()

    df = raw_df.copy()
    df = clean_telco_data(df)
    df = create_features(df)

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Align columns expected by the fitted preprocessor
    expected_cols = list(preprocessor.feature_names_in_)
    for c in expected_cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df[expected_cols]

    X = preprocessor.transform(df)
    proba = model.predict_proba(X)[:, 1]
    return proba