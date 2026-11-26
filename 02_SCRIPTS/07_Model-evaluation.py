# SCRIPT 07: Evaluate saved pipelines on the test set.
# Loads the full pipelines produced by script 06.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn import set_config
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

# Custom transformers must be importable for pickle to find them.
from custom_transformers import ZeroToNaN, FeatureEngineer  # noqa: F401

# Ensure output folders exist.
os.makedirs("03_OUTPUTS/figures", exist_ok=True)
os.makedirs("03_OUTPUTS/tables", exist_ok=True)

# Force pandas output so pipeline steps that use column names work.
set_config(transform_output="pandas")

TARGET = "diabetes"

MODELS = {
    "LogisticRegression": "03_OUTPUTS/models/LogisticRegression.pkl",
    "RandomForest": "03_OUTPUTS/models/RandomForest.pkl",
    "XGBoost": "03_OUTPUTS/models/XGBoost.pkl",
}

X_test = pd.read_csv("01_RAW_DATA/X_test.csv")
y_test = pd.read_csv("01_RAW_DATA/y_test.csv")[TARGET].values

pipelines = {}
for name, path in MODELS.items():
    if Path(path).exists():
        pipelines[name] = joblib.load(path)
        print(f"Loaded {path}")
    else:
        print(f"[skip] {path} not found")

if not pipelines:
    raise SystemExit("No models found. Run script 06 first.")

# ---------------------------------------------------------------------------
# Confusion matrices
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, len(pipelines), figsize=(5 * len(pipelines), 4))
if len(pipelines) == 1:
    axes = [axes]
for ax, (name, model) in zip(axes, pipelines.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["No", "Yes"], yticklabels=["No", "Yes"],
    )
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/confusion_matrices.png", dpi=300)
plt.close()

# ---------------------------------------------------------------------------
# Classification reports
# ---------------------------------------------------------------------------
for name, model in pipelines.items():
    y_pred = model.predict(X_test)
    print(f"\n{name} classification report:")
    print(classification_report(
        y_test, y_pred, target_names=["No Diabetes", "Diabetes"]
    ))

# ---------------------------------------------------------------------------
# ROC curves
# ---------------------------------------------------------------------------
plt.figure(figsize=(8, 7))
for name, model in pipelines.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC curves")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/roc_curves.png", dpi=300)
plt.close()

# ---------------------------------------------------------------------------
# Precision-Recall curves
# ---------------------------------------------------------------------------
plt.figure(figsize=(8, 7))
for name, model in pipelines.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    p, r, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    plt.plot(r, p, lw=2, label=f"{name} (AP = {ap:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall curves")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/precision_recall_curves.png", dpi=300)
plt.close()

# ---------------------------------------------------------------------------
# Evaluation summary table
# ---------------------------------------------------------------------------
rows = []
for name, model in pipelines.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    rows.append({
        "Model": name,
         "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
         "Test_N": int(len(y_test)),
        "Accuracy": (tp + tn) / (tp + tn + fp + fn),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Precision": tp / (tp + fp),
        "F1": 2 * tp / (2 * tp + fp + fn),
        "AUC": auc(fpr, tpr),
        "AvgPrecision": average_precision_score(y_test, y_prob),
    })

summary = pd.DataFrame(rows).sort_values("AUC", ascending=False)
print("\nEvaluation summary:")
print(summary.to_string(index=False))
summary.to_csv("03_OUTPUTS/tables/evaluation_summary.csv", index=False)