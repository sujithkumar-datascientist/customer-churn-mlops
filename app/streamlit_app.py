import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


import streamlit as st
import pandas as pd
from pathlib import Path
import json

from src.inference import predict_proba, get_project_root

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

ROOT = get_project_root()
RAW_PATH = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
META_PATH = ROOT / "models" / "best_model_meta.json"
COMP_PATH = ROOT / "models" / "model_comparison.csv"

st.title("Customer Churn Prediction (MLOps Project)")

# Load raw data (local file exists because you downloaded it)
df_raw = pd.read_csv(RAW_PATH)

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Select a customer from dataset")
    idx = st.number_input("Row index", min_value=0, max_value=len(df_raw) - 1, value=0, step=1)
    threshold = st.slider("Decision threshold", 0.1, 0.9, 0.5, 0.05)

    row = df_raw.iloc[[int(idx)]].copy()
    st.write("Actual Churn:", row["Churn"].values[0])

    if st.button("Predict"):
        proba = float(predict_proba(row)[0])
        pred = int(proba >= threshold)

        st.metric("Churn probability", f"{proba:.2%}")
        st.write("Predicted class:", "Churn" if pred == 1 else "No churn")

with col2:
    st.subheader("Model summary")
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        st.write("Best model:", meta["best_model"])
        st.json(meta["metrics"])

    st.subheader("Model comparison")
    if COMP_PATH.exists():
        comp = pd.read_csv(COMP_PATH, index_col=0)
        st.dataframe(comp.style.highlight_max(axis=0))
    else:
        st.info("model_comparison.csv not found (may be ignored by git).")