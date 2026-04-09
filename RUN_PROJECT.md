This file is a quick “how do I run this project again” guide.



A) Run with Docker (fastest)



1\) Go to project folder:

```bat

cd /d D:\\project\\customer-churn-mlops



2\) Start Docker Desktop:

Wait until it shows “Docker is running”.



3\) Start the stack:

bat

docker compose up --build



4\) Open services:

Streamlit: http://localhost:8501

FastAPI docs: http://localhost:8000/docs

MLflow UI: http://localhost:5000



5\) Stop

bat

docker compose down

Note: Docker uses the models/ folder from your PC (mounted as a volume).



* Ensure these exist before running Docker:

bat

dir models\\best\_model.joblib

dir models\\preprocessor.joblib







\### If missing, run locally once (see section B).



B) Run locally (best for development \& retraining)

1\) Go to project folder

bat

cd /d D:\\project\\customer-churn-mlops



2\) Activate venv

bat

venv\\Scripts\\activate



If venv is missing (fresh clone):

bat

python -m venv venv

venv\\Scripts\\activate

python -m pip install --upgrade pip

pip install -r requirements.txt



3\) Dataset (only if raw data is missing)

Check:

bat

dir data\\raw



If missing, download from Kaggle:

bat

kaggle datasets download -d blastchar/telco-customer-churn -p data\\raw --unzip



4\) Preprocess

bat

python -u src\\feature\_engineering.py



5\) Train models (creates model artifacts)

bat

python -u src\\model\_training.py



6\) Run services (choose)

Streamlit:

bat

python -m streamlit run app\\streamlit\_app.py



FastAPI:

bat

python -m uvicorn app.api:app --reload --port 8000



MLflow:

bat

python -m mlflow ui --backend-store-uri mlruns --port 5000



7\) Run tests

bat

python -m pytest -q





C) EDA Notebook

Run:

bat

jupyter notebook



Open:

notebooks/01\_eda.ipynb







Quick note (important)

If you ever clone the repo to a brand new machine, remember:

The Kaggle CSV is not in the repo (by design), so you must download it.

models/\*.joblib are also not committed; you’ll need to run preprocessing + training once (or run Docker after generating them).



