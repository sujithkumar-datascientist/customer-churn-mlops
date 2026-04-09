import os
import sys
import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# Make project root importable (so `from src...` works)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import predict_proba, get_project_root  # noqa: E402


st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

ROOT = get_project_root()
RAW_PATH = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
META_PATH = ROOT / "models" / "best_model_meta.json"
COMP_PATH = ROOT / "models" / "model_comparison.csv"

API_URL = os.getenv("API_URL", "").strip().rstrip("/")  # e.g. http://api:8000 in Docker


def api_predict(payload: dict, threshold: float) -> tuple[float, int]:
    """Call FastAPI service and return (probability, prediction)."""
    r = requests.post(
        f"{API_URL}/predict?threshold={threshold}",
        json={"data": payload},
        timeout=10,
    )
    r.raise_for_status()
    out = r.json()
    return float(out["churn_probability"]), int(out["churn_prediction"])


def local_predict(payload: dict, threshold: float) -> tuple[float, int]:
    """Local prediction using saved model + preprocessor."""
    row = pd.DataFrame([payload])
    proba = float(predict_proba(row)[0])
    pred = int(proba >= threshold)
    return proba, pred


def predict(payload: dict, threshold: float) -> tuple[float, int, str]:
    """
    Predict using API if configured, otherwise local.
    Returns (proba, pred, mode_used).
    """
    if API_URL:
        try:
            proba, pred = api_predict(payload, threshold)
            return proba, pred, f"API ({API_URL})"
        except Exception as e:
            # fallback to local
            proba, pred = local_predict(payload, threshold)
            return proba, pred, f"Local fallback (API error: {e})"
    else:
        proba, pred = local_predict(payload, threshold)
        return proba, pred, "Local"


st.title("Customer Churn Prediction (MLOps Project)")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05)
    st.caption(f"Prediction mode: **{'API' if API_URL else 'Local'}**")
    if API_URL:
        st.caption(f"API_URL = {API_URL}")


tab1, tab2 = st.tabs(["Prediction", "Model & Metrics"])

# ---------------------------
# TAB 1: PREDICTION
# ---------------------------
with tab1:
    st.subheader("Predict churn")

    # Optional: dataset row picker (only if raw CSV exists)
    df_raw = None
    if RAW_PATH.exists():
        try:
            df_raw = pd.read_csv(RAW_PATH)
        except Exception as e:
            st.warning(f"Could not read raw CSV: {e}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Option A — Manual input (works everywhere)")
        with st.form("manual_form"):
            tenure = st.number_input("tenure (months)", min_value=0, max_value=72, value=12, step=1)
            monthly = st.number_input("MonthlyCharges", min_value=0.0, max_value=500.0, value=70.0, step=1.0)
            total = st.number_input("TotalCharges", min_value=0.0, max_value=50000.0, value=840.0, step=10.0)

            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=0)
            internet = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"], index=1)
            payment = st.selectbox(
                "PaymentMethod",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                index=0,
            )
            tech_support = st.selectbox("TechSupport", ["Yes", "No"], index=1)

            submitted = st.form_submit_button("Predict (manual)")

        if submitted:
            payload = {
                "tenure": tenure,
                "MonthlyCharges": monthly,
                "TotalCharges": total,
                "Contract": contract,
                "InternetService": internet,
                "PaymentMethod": payment,
                "TechSupport": tech_support,
            }

            proba, pred, mode_used = predict(payload, threshold)
            st.caption(f"Mode used: {mode_used}")
            st.metric("Churn probability", f"{proba:.2%}")
            st.write("Prediction:", "Churn" if pred == 1 else "No churn")

    with col2:
        st.markdown("### Option B — Pick a row from dataset (local only)")
        if df_raw is None:
            st.info("Raw CSV not available in this environment. Use manual input.")
        else:
            idx = st.number_input("Row index", min_value=0, max_value=len(df_raw) - 1, value=0, step=1)
            row = df_raw.iloc[int(idx)].to_dict()

            actual = row.get("Churn", None)
            if actual is not None:
                st.write("Actual Churn:", actual)

            if st.button("Predict (row)"):
                # Remove target if present (not required)
                row.pop("Churn", None)
                proba, pred, mode_used = predict(row, threshold)

                st.caption(f"Mode used: {mode_used}")
                st.metric("Churn probability", f"{proba:.2%}")
                st.write("Prediction:", "Churn" if pred == 1 else "No churn")


# ---------------------------
# TAB 2: MODEL & METRICS
# ---------------------------
with tab2:
    st.subheader("Model summary")

    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        st.write("Best model:", meta.get("best_model"))
        st.json(meta.get("metrics", {}))
    else:
        st.warning("best_model_meta.json not found. Train the models first.")

    st.subheader("Model comparison")
    if COMP_PATH.exists():
        comp = pd.read_csv(COMP_PATH, index_col=0)
        st.dataframe(comp.style.highlight_max(axis=0))
    else:
        st.info("model_comparison.csv not found (may be ignored by git).")