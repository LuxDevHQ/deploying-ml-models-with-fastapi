# Deploying Machine Learning Models with FastAPI

This repository is a **LuxDevHQ hands-on workshop** demonstrating how trained machine learning models move from exploratory Jupyter notebooks into reusable model artifacts and, in the next stage, APIs.

## Projects

### 1. Iris Flower Classification

A beginner-friendly multiclass classification example that predicts flower species from sepal and petal measurements.

### 2. Smartphone Usage and Addiction Prediction

A binary classification project that predicts smartphone-addiction risk from user behavior and wellbeing features, while excluding identifiers and a leakage-prone post-assessment category.

### 3. Telco Customer Churn

A binary classification project that predicts whether a telecommunications customer is likely to churn from account, service, contract, and billing information.

## Overall Learning Flow

```text
Dataset
   ↓
Jupyter Notebook
   ↓
Data Preparation
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Scikit-learn Pipeline
   ↓
Joblib Model
   ↓
FastAPI
   ↓
REST API
   ↓
Frontend / Mobile App / Dashboard
```

The current stage covers everything through the Joblib artifact: understanding data, leakage-safe preparation, comparing classifiers, choosing a model, and saving preprocessing plus prediction logic as one pipeline. It does **not** implement FastAPI or a frontend. The next stage will expose these prepared models through FastAPI.

## Repository Structure

```text
deploying-ml-models-with-fastapi/
│
├── Iris Flower Classification/
│   ├── Iris.csv
│   ├── model_training.ipynb
│   ├── models/
│   │   └── iris_model.joblib
│   └── README.md
│
├── Smartphone Usage and Addiction Prediction/
│   ├── Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv
│   ├── model_training.ipynb
│   ├── models/
│   │   └── smartphone_addiction_model.joblib
│   └── README.md
│
├── Telco Customer Churn/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   ├── model_training.ipynb
│   ├── models/
│   │   └── churn_model.joblib
│   └── README.md
│
├── requirements.txt
└── README.md
```

## Run the Notebooks

Create an environment, install the dependencies, launch Jupyter, then run each notebook from its own project directory so its relative dataset and `models/` paths resolve naturally.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Each notebook trains Logistic Regression and Random Forest pipelines, compares held-out metrics, serializes the macro-F1 winner, reloads it, and verifies a prediction on a new observation.
