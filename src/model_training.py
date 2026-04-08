from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config() -> dict:
    cfg_path = get_project_root() / "config" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_processed_data(target: str):
    root = get_project_root()
    train_path = root / "data" / "processed" / "train_data.csv"
    test_path = root / "data" / "processed" / "test_data.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    y_train = train_df.pop(target)
    y_test = test_df.pop(target)

    return train_df, test_df, y_train, y_test


def compute_metrics(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)

    # some models might not have predict_proba; but ours do
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }


def log_confusion_matrix(y_test, y_pred, out_path: Path):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(values_format="d")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    config = load_config()
    root = get_project_root()

    target = config["features"]["target"]

    # MLflow setup (local filesystem tracking)
    mlruns_dir = (root / "mlruns").resolve()
    mlflow.set_tracking_uri(mlruns_dir.as_uri())  # safe on Windows
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    X_train, X_test, y_train, y_test = load_processed_data(target)

    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}, Target: {target}")

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
        ),
    }

    results = {}

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            logger.info(f"Training {name}...")
            mlflow.log_param("model_name", name)

            # Log model hyperparams
            try:
                mlflow.log_params(model.get_params())
            except Exception:
                pass

            model.fit(X_train, y_train)

            metrics = compute_metrics(model, X_test, y_test)
            mlflow.log_metrics(metrics)

            # Confusion matrix artifact
            y_pred = model.predict(X_test)
            cm_path = root / "reports" / f"cm_{name}.png"
            cm_path.parent.mkdir(parents=True, exist_ok=True)
            log_confusion_matrix(y_test, y_pred, cm_path)
            mlflow.log_artifact(str(cm_path))

            # Log model artifact
            mlflow.sklearn.log_model(model, artifact_path="model")

            results[name] = metrics
            logger.info(f"{name} metrics: {metrics}")

    # Compare & save best
    results_df = pd.DataFrame(results).T.sort_values("roc_auc", ascending=False)
    comp_path = root / "models" / "model_comparison.csv"
    results_df.to_csv(comp_path)
    logger.info(f"Saved comparison: {comp_path}")

    best_name = results_df.index[0]
    best_model = models[best_name]

    # Save best model locally (ignored by git because *.joblib)
    best_model_path = root / "models" / "best_model.joblib"
    joblib.dump(best_model, best_model_path)

    meta = {
        "best_model": best_name,
        "metrics": results_df.loc[best_name].to_dict(),
    }
    meta_path = root / "models" / "best_model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info(f"Best model: {best_name} | ROC-AUC={meta['metrics']['roc_auc']:.4f}")
    logger.info(f"Saved: {best_model_path}")
    logger.info(f"Saved: {meta_path}")


if __name__ == "__main__":
    main()