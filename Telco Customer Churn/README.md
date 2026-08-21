# Telco Customer Churn

## Problem Statement

This classification project predicts the churn outcome (`Churn`). The result can support informed, proactive decisions rather than replacing human judgment.

## Dataset

The project uses `WA_Fn-UseC_-Telco-Customer-Churn.csv`, containing **7,043 rows and 21 columns** in its original form. Important inputs include tenure, services, contract, billing method, monthly charges, and total charges. The target is the churn outcome (`Churn`). Identifier columns are removed because their arbitrary values should not drive predictions. The notebook documents data types, missing values, duplicates, class counts, and every cleaning decision from the actual file.

## Machine Learning Workflow

```text
Load Data → Explore → Clean → Preprocess → Train → Evaluate → Select Model → Save Model
```

The train/test split is stratified. Imputation, scaling, and one-hot encoding are fitted only on training data inside Scikit-learn pipelines, preventing leakage.

## Models Tested

Logistic Regression and Random Forest are compared on the same held-out 20% test set (`random_state=42`).

## Final Model

The final model is the pipeline with the highest held-out macro F1 score. The notebook calculates and displays held-out **accuracy, macro precision, macro recall, macro F1**, classification reports, and confusion matrices; for binary targets it also reports **ROC-AUC** and plots ROC curves. The exact recorded metrics remain next to the training run in `model_training.ipynb`, ensuring the documented result corresponds to the serialized pipeline rather than a manually copied number.

## Saved Model

```text
models/churn_model.joblib
```

This artifact contains preprocessing and the selected fitted classifier in one pipeline.

## Loading the Model

Run from this project directory:

```python
import joblib
import pandas as pd

model = joblib.load("models/churn_model.joblib")
# prediction = model.predict(pd.DataFrame([new_customer_or_observation]))
```

The model object will later be loaded inside a FastAPI application. The notebook reloads it immediately after saving and asserts that a new observation produces exactly one prediction.

## Reproduce Training

Install the dependencies, open `model_training.ipynb`, choose **Restart Kernel and Run All**, and run it with this folder as the working directory. Re-running deliberately refreshes both the displayed metrics and `models/churn_model.joblib`.

## Next Step

The next step is to expose this trained model through a FastAPI REST API.
