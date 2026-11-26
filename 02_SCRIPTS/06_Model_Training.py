# SCRIPT 06: Train pipelines with GridSearchCV.
# Pipeline = zero->NaN -> imputer -> feature engineering -> scaler -> model.
# Everything (imputer, scaler, engineering) is fit on the training set only,
# so there is no data leakage from the test set.

import os
import json 
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn import set_config
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

# Custom transformers live in this module so pickles load cleanly elsewhere.
from custom_transformers import ZeroToNaN, FeatureEngineer

# Ensure output folders exist, even if script 01 was not run.
os.makedirs("03_OUTPUTS/figures", exist_ok=True)
os.makedirs("03_OUTPUTS/tables", exist_ok=True)
os.makedirs("03_OUTPUTS/models", exist_ok=True)

set_config(transform_output="pandas")

RANDOM_STATE = 42
TARGET = "diabetes"


def build_pipeline(model):
    return Pipeline([
        ("zero_to_nan", ZeroToNaN()),
        ("imputer", SimpleImputer(strategy="median")),
        ("engineer", FeatureEngineer()),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


# ---------------------------------------------------------------------------
# Load the train/test split produced by script 03.
# NaNs are preserved in the CSVs; imputation happens inside the pipeline.
# ---------------------------------------------------------------------------
X_train = pd.read_csv("01_RAW_DATA/X_train.csv")
X_test = pd.read_csv("01_RAW_DATA/X_test.csv")
y_train = pd.read_csv("01_RAW_DATA/y_train.csv")[TARGET].values
y_test = pd.read_csv("01_RAW_DATA/y_test.csv")[TARGET].values

print(f"Train: {X_train.shape}  Test: {X_test.shape}")

# ---------------------------------------------------------------------------
# Candidate models and hyperparameter grids
# ---------------------------------------------------------------------------
candidates = {
    "LogisticRegression": (
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        {"model__C": [0.01, 0.1, 1, 10]},
    ),
    "RandomForest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {"model__n_estimators": [50, 100, 200],
         "model__max_depth": [None, 10, 20]},
    ),
    "XGBoost": (
        XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
        {"model__n_estimators": [50, 100, 200],
         "model__max_depth": [3, 6, 9]},
    ),
}

# ---------------------------------------------------------------------------
# Baseline cross-validation
# ---------------------------------------------------------------------------
print("\nBaseline cross-validation (AUC):")
for name, (model, _) in candidates.items():
    pipe = build_pipeline(model)
    scores = cross_val_score(
        pipe, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1
    )
    print(f"  {name}: {scores.mean():.3f} +/- {scores.std():.3f}")

# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------
best_models = {}
cv_rows = []

for name, (model, grid) in candidates.items():
    print(f"\nTuning {name} ...")

    search = GridSearchCV(
        build_pipeline(model),
        grid,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
        error_score="raise",
    )

    search.fit(X_train, y_train)

    best_models[name] = search.best_estimator_

    cv_rows.append({
        "Model": name,
        "Best_CV_AUC": search.best_score_,
        "CV_AUC_SD": search.cv_results_[
            "std_test_score"
        ][search.best_index_],
        "Best_Parameters": json.dumps(
            search.best_params_,
            sort_keys=True
        ),
    })

    print(f"  Best parameters: {search.best_params_}")
    print(f"  Best CV AUC: {search.best_score_:.3f}")

cv_summary = pd.DataFrame(cv_rows).sort_values(
    "Best_CV_AUC",
    ascending=False
)

cv_summary.to_csv(
    "03_OUTPUTS/tables/cv_results.csv",
    index=False
)

preferred_model = cv_summary.iloc[0]["Model"]

with open(
    "03_OUTPUTS/tables/preferred_model.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(preferred_model + "\n")

print(
    "\nPreferred model by training cross-validation:",
    preferred_model
)

# ---------------------------------------------------------------------------
# Save full pipelines (imputer + engineer + scaler + model)
# ---------------------------------------------------------------------------
for name, model in best_models.items():
    path = f"03_OUTPUTS/models/{name}.pkl"
    joblib.dump(model, path)
    print(f"Saved {path}")

# ---------------------------------------------------------------------------
# Train vs test comparison
# ---------------------------------------------------------------------------
rows = []
for name, model in best_models.items():
    train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    rows.append({"Model": name, "Train AUC": train_auc, "Test AUC": test_auc})

comparison = pd.DataFrame(rows)
print("\nModel comparison:")
print(comparison)
comparison.to_csv("03_OUTPUTS/tables/model_comparison.csv", index=False)

# Plot
plt.figure(figsize=(9, 5))
x = np.arange(len(comparison))
w = 0.35
plt.bar(x - w / 2, comparison["Train AUC"], w, label="Train AUC")
plt.bar(x + w / 2, comparison["Test AUC"], w, label="Test AUC")
plt.xticks(x, comparison["Model"])
plt.ylim(0, 1)
plt.ylabel("AUC")
plt.title("Model performance comparison")
plt.legend()
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/model_comparison.png", dpi=300)
plt.close()
print("Plot saved.")