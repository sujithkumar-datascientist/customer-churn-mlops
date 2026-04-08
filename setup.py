from setuptools import setup, find_packages

setup(
    name="customer-churn-mlops",
    version="0.1.0",
    description="Customer Churn Prediction with MLOps",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "mlflow>=2.5.0",
    ],
)
