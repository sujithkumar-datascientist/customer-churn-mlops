from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class Paths:
    project_root: Path
    config_path: Path
    raw_path: Path
    processed_dir: Path
    models_dir: Path


def get_project_root() -> Path:
    # src/feature_engineering.py -> project root is parent of "src"
    return Path(__file__).resolve().parents[1]


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_paths(config: dict) -> Paths:
    project_root = get_project_root()
    config_path = project_root / "config" / "config.yaml"
    raw_path = project_root / config["data"]["raw_path"]
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    return Paths(project_root, config_path, raw_path, processed_dir, models_dir)


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Convert TotalCharges from object -> numeric (spaces become NaN)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Tenure group
    if "tenure" in df.columns:
        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["0-1y", "1-2y", "2-4y", "4-6y"],
        ).astype(str)

    # Has internet (InternetService is DSL/Fiber optic/No)
    if "InternetService" in df.columns:
        df["has_internet"] = (df["InternetService"] != "No").astype(int)

    # Total services count (only Yes/No columns)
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

    # Charge ratio
    if "MonthlyCharges" in df.columns and "TotalCharges" in df.columns:
        df["charge_ratio"] = df["TotalCharges"] / (df["MonthlyCharges"].replace(0, np.nan))
        # Keep finite values only; rest will be imputed later
        df["charge_ratio"] = df["charge_ratio"].replace([np.inf, -np.inf], np.nan)

    return df


def prepare_target(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    df = df.copy()
    if df[target_col].dtype == "object":
        # Telco: Yes/No
        df[target_col] = (df[target_col] == "Yes").astype(int)
    return df


def build_preprocessor(config: dict, categorical_cols: list[str], numerical_cols: list[str]) -> ColumnTransformer:
    missing_method = config["preprocessing"]["handle_missing"]
    scaling_method = config["preprocessing"]["scaling_method"]
    encoding_method = config["preprocessing"]["encoding_method"]

    if missing_method not in {"median", "mean", "most_frequent"}:
        raise ValueError("handle_missing must be one of: median, mean, most_frequent")

    if encoding_method != "onehot":
        raise NotImplementedError("Only encoding_method=onehot is implemented in this phase.")

    if scaling_method == "standard":
        scaler = StandardScaler()
    elif scaling_method == "minmax":
        scaler = MinMaxScaler()
    elif scaling_method == "robust":
        scaler = RobustScaler()
    else:
        raise ValueError("scaling_method must be one of: standard, minmax, robust")

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=missing_method)),
            ("scaler", scaler),
        ]
    )

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numerical_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def main() -> None:
    config = load_config(get_project_root() / "config" / "config.yaml")
    paths = make_paths(config)

    logger.info(f"Loading raw data from: {paths.raw_path}")
    df = pd.read_csv(paths.raw_path)

    target_col = config["features"]["target"]
    cat_cols = config["features"]["categorical"].copy()
    num_cols = config["features"]["numerical"].copy()

    # Basic cleaning + feature creation
    df = clean_telco_data(df)
    df = create_features(df)
    df = prepare_target(df, target_col)

    # Update columns lists if we created new features
    # tenure_group is categorical, has_internet/total_services/charge_ratio are numeric
    if "tenure_group" in df.columns and "tenure_group" not in cat_cols:
        cat_cols.append("tenure_group")
    for new_num in ["has_internet", "total_services", "charge_ratio"]:
        if new_num in df.columns and new_num not in num_cols:
            num_cols.append(new_num)

    # Drop identifier-like columns if present (Telco has customerID)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Keep only required columns + target (avoid surprises)
    used_cols = [c for c in (cat_cols + num_cols + [target_col]) if c in df.columns]
    df = df[used_cols]

    # Split
    test_size = float(config["data"]["test_size"])
    random_state = int(config["data"]["random_state"])

    X = df.drop(columns=[target_col])
    y = df[target_col]

    logger.info("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Fit preprocessor on train, transform train/test
    logger.info("Building preprocessing pipeline...")
    preprocessor = build_preprocessor(config, categorical_cols=cat_cols, numerical_cols=num_cols)

    logger.info("Fitting preprocessor on train and transforming train/test...")
    X_train_arr = preprocessor.fit_transform(X_train)
    X_test_arr = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    X_train_proc = pd.DataFrame(X_train_arr, columns=feature_names)
    X_test_proc = pd.DataFrame(X_test_arr, columns=feature_names)

    train_df = X_train_proc.copy()
    train_df[target_col] = y_train.to_numpy()

    test_df = X_test_proc.copy()
    test_df[target_col] = y_test.to_numpy()

    # Save outputs
    train_path = paths.processed_dir / "train_data.csv"
    test_path = paths.processed_dir / "test_data.csv"
    preproc_path = paths.models_dir / "preprocessor.joblib"
    feat_path = paths.models_dir / "feature_names.json"

    logger.info(f"Saving processed train: {train_path}")
    train_df.to_csv(train_path, index=False)

    logger.info(f"Saving processed test: {test_path}")
    test_df.to_csv(test_path, index=False)

    logger.info(f"Saving preprocessor: {preproc_path}")
    joblib.dump(preprocessor, preproc_path)

    logger.info(f"Saving feature names: {feat_path}")
    feat_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")

    logger.info("Done.")
    logger.info(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    logger.info(f"Num features after encoding: {len(feature_names)}")


if __name__ == "__main__":
    main()