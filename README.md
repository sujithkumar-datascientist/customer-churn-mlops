# Customer Churn Prediction (End-to-End Data Science + MLOps)
This repository contains an end-to-end machine learning project to predict **customer churn** using the Kaggle *Telco Customer Churn* dataset.  

## Data Source & Attribution
- Dataset: **Telco Customer Churn** (Kaggle)
  - Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
  - Note: The raw dataset is **not included** in this repository. To reproduce results, download it using the Kaggle API as described in this README.
- All project code and documentation in this repository are created by the author of this repo unless otherwise stated.

It includes:
- EDA in **Jupyter Notebook**
- A reproducible preprocessing pipeline in `src/`
- Model training + experiment tracking with **MLflow**
- A **FastAPI** prediction service
- A **Streamlit** dashboard (UI) that can call the API
- Full containerization using **Docker + docker-compose**
- Basic automated testing with **pytest**
- CI pipeline with **GitHub Actions**

### Screenshots: 
### Streamlit Dashboard (Prediction)
![Streamlit prediction](assets/screenshots/streamlit_prediction.png)

### MLflow Experiment Tracking
![MLflow runs](assets/screenshots/mlflow_runs.png)

### FastAPI Swagger UI
![FastAPI docs](assets/screenshots/fastapi_swagger.png)

### Jupyter EDA Analysis
![EDA Analysis](assets/screenshots/jupyter_eda_analysis.png)

### Docker Containers
![Dockert contain](assets/screenshots/Docker_containers.png)

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Tech Stack](#2-tech-stack)
- [3. Repository Structure](#3-repository-structure)
- [4. How to Re-run Everything (From Scratch)](#4-how-to-re-run-everything-from-scratch)
  - [4.1 Local Setup (Windows)](#41-local-setup-windows)
  - [4.2 Download Dataset (Kaggle)](#42-download-dataset-kaggle)
  - [4.3 Run EDA (Jupyter)](#43-run-eda-jupyter)
  - [4.4 Preprocess + Feature Engineering](#44-preprocess--feature-engineering)
  - [4.5 Train Models + Log to MLflow](#45-train-models--log-to-mlflow)
  - [4.6 Run the API (FastAPI)](#46-run-the-api-fastapi)
  - [4.7 Run the Dashboard (Streamlit)](#47-run-the-dashboard-streamlit)
- [5. Docker (Production-like Run)](#5-docker-production-like-run)
- [6. Testing](#6-testing)
- [7. MLflow Tracking](#7-mlflow-tracking)
- [8. DVC (Data Versioning)](#8-dvc-data-versioning)
- [9. GitHub Actions CI](#9-github-actions-ci)
- [10. Troubleshooting (Windows Notes)](#10-troubleshooting-windows-notes)
- [11. Notes / Next Improvements](#11-notes--next-improvements)

---

## 1. Project Overview

### Problem
Predict whether a customer will churn (cancel their subscription) using customer account + service features.

- **Type**: Binary classification
- **Target column**: `Churn`
- **Dataset**: Kaggle - Telco Customer Churn

### What this project demonstrates (skills)
- Data understanding & EDA (Jupyter)
- Practical feature engineering + preprocessing with `sklearn` pipelines
- Reproducible training (scripts, config-driven)
- Experiment tracking with MLflow
- Serving: FastAPI + Streamlit
- Containerization: Docker + docker-compose
- CI: GitHub Actions (pytest)

---

## 2. Tech Stack

- Python (developed on Windows)
- pandas, numpy, scikit-learn, xgboost
- MLflow (tracking + UI)
- DVC (data tracking)
- FastAPI + Uvicorn (API service)
- Streamlit (dashboard)
- Docker + docker-compose
- pytest + GitHub Actions (CI)

---

## 3. Repository Structure
customer-churn-mlops/
├── app/
│ ├── api.py # FastAPI inference service
│ └── streamlit_app.py # Streamlit dashboard (UI)
├── config/
│ └── config.yaml # Config file (paths, columns, params)
├── data/
│ ├── raw/ # Raw dataset location (NOT committed)
│ └── processed/ # Processed train/test CSVs (ignored by git)
├── models/
│ ├── best_model.joblib # Saved best model (ignored by git)
│ ├── preprocessor.joblib # Saved preprocessing pipeline (ignored by git)
│ ├── feature_names.json # Feature list from preprocessing
│ ├── best_model_meta.json # Metadata about best model + metrics
│ └── model_comparison.csv # Model comparison table (committed)
├── mlruns/ # MLflow tracking data (usually not committed)
├── notebooks/
│ └── 01_eda.ipynb # EDA notebook
├── reports/
│ ├── figures/ # EDA plots
│ └── cm_*.png # confusion matrices from training
├── src/
│ ├── feature_engineering.py # preprocessing + feature engineering pipeline
│ ├── model_training.py # train models + MLflow logging
│ └── inference.py # inference helper (loads artifacts, predicts)
├── tests/
│ └── test_inference.py # pytest test(s)
├── .github/workflows/ci.yml # GitHub Actions pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt # dev + full dependencies
├── requirements-app.txt # minimal runtime dependencies for Docker
└── README.md

## 4. How to Re-run Everything (From Scratch)

> This section is written so that even if you return months later, you can reproduce everything.

### 4.1 Local Setup (Windows)

#### Prerequisites
- Git for Windows
- Python installed (3.11 recommended)
- (Optional) Docker Desktop if you want container run
- Kaggle account for dataset download

#### Clone repo
git clone https://github.com/sujithkumar-datascientist/customer-churn-mlops.git
cd customer-churn-mlops

#### Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

#### Install dependencies
For development (notebooks + tests + tools):
python -m pip install --upgrade pip
pip install -r requirements.txt

### Download Dataset (Kaggle)
Raw dataset is not committed into git. You must download it.

Setup Kaggle API key
Go to Kaggle: https://www.kaggle.com/account
Create API token → downloads kaggle.json
Place kaggle.json here:
bat
mkdir "%USERPROFILE%\.kaggle"
copy "%USERPROFILE%\Downloads\kaggle.json" "%USERPROFILE%\.kaggle\kaggle.json"

Download dataset into data/raw
bat
kaggle datasets download -d blastchar/telco-customer-churn -p data\raw --unzip

Expected file:
text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv

### Run EDA (Jupyter)
EDA is stored in:

notebooks/01_eda.ipynb
Figures saved into reports/figures/
Summary written into reports/eda_summary.txt

Run Jupyter:
bat
jupyter notebook

Open notebooks/01_eda.ipynb and run cells.
Tip: You can also run notebooks inside VS Code using the Jupyter extension.

###  Preprocess + Feature Engineering
This step creates:
data/processed/train_data.csv
data/processed/test_data.csv
models/preprocessor.joblib
models/feature_names.json

Run:
bat
python -u src\feature_engineering.py

### Train Models + Log to MLflow
This step:
trains multiple models (LogReg, RF, XGBoost)
logs runs to mlruns/ with MLflow
saves confusion matrices into reports/
saves:
models/best_model.joblib
models/best_model_meta.json
models/model_comparison.csv

Run:
bat
python -u src\model_training.py

### Run the API (FastAPI)
Start API server:

bat:
python -m uvicorn app.api:app --reload --port 8000

Check:
Health: http://127.0.0.1:8000/health
Swagger docs: http://127.0.0.1:8000/docs

Example prediction (PowerShell):
PowerShell:

$body = @{
  data = @{
    tenure = 12
    MonthlyCharges = 70.0
    TotalCharges = 840.0
    Contract = "Month-to-month"
    InternetService = "Fiber optic"
    PaymentMethod = "Electronic check"
    TechSupport = "No"
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:8000/predict?threshold=0.5" `
  -ContentType "application/json" `
  -Body $body

### Run the Dashboard (Streamlit)
Run:
bat
python -m streamlit run app\streamlit_app.py

Then open: http://localhost:8501
The Streamlit app supports:
Manual input form (works everywhere)
Dataset row selection (only if raw CSV exists locally)
API mode if API_URL is set (used in Docker)

###  Docker (Production-like Run)
This runs 3 services:
FastAPI: http://localhost:8000
Streamlit: http://localhost:8501
MLflow: http://localhost:5000

5.1 IMPORTANT: ensure model artifacts exist on host
Docker mounts ./models into containers. You must have:
models/best_model.joblib
models/preprocessor.joblib

Check:
bat
dir models\best_model.joblib
dir models\preprocessor.joblib

If missing, generate them:
bat
python -u src\feature_engineering.py
python -u src\model_training.py

5.2 Build and run
bat
docker compose up --build

Stop:
bat
docker compose down

### Testing
Run tests:
bat
python -m pytest -q

Note:
In CI, the inference test may be skipped if model artifacts are not present (because joblib models are not committed to git).

### MLflow Tracking
MLflow runs are written to local directory mlruns/.
Run MLflow UI locally:
bat
python -m mlflow ui --backend-store-uri mlruns --port 5000

Open: http://127.0.0.1:5000

### DVC (Data Versioning)
This repo uses DVC to track raw data changes without committing the dataset to git.
Key concepts:
The dataset is stored locally in data/raw/...csv
DVC stores a pointer file: data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc
The actual CSV is ignored by git

Typical commands:
bat
dvc status

"Note: A DVC remote (S3/GDrive/etc.) is not configured here; dataset is downloaded via Kaggle"

### GitHub Actions CI
Workflow file:
.github/workflows/ci.yml

It runs on every push/PR:
- installs dependencies
- runs pytest -q

Check runs in GitHub:
Repo → Actions tab → CI workflow.

###  Troubleshooting (Windows Notes)
A) streamlit not recognized
Use:
bat
python -m streamlit run app\streamlit_app.py

B) mlflow ui crashes (pydantic issue)
This repo uses Pydantic v2. Keep mlflow pinned to the working version in requirements.

C) TotalCharges becomes NaN during preprocessing
In the Kaggle Telco dataset, TotalCharges sometimes contains blank strings/spaces.
We convert using:
Python
- pd.to_numeric(errors="coerce")
so invalid entries become NaN and later are imputed.

D) mkdir -p fails on Windows CMD
Use:
bat
- mkdir folder\subfolder
(-p is bash, not CMD.)

E) pytest not recognized
Run:
bat
- python -m pytest -q

### Notes / Next Improvements
If extending this project:
Add Optuna for hyperparameter tuning
Add real monitoring (Evidently) using a Pydantic v2 compatible version
Add a training pipeline (Makefile or task runner) and artifact versioning
Add model registry workflow and deploy to cloud
Add data drift checks + scheduled retraining


Author
Sujith Kumar
GitHub: https://github.com/sujithkumar-datascientist