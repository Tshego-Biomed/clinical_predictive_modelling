# SCRIPT 08: Extract feature importances / coefficients from saved pipelines.
# No hardcoded results: everything is read from saved artefacts.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn import set_config
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Custom transformers must be importable for pickle to find them.
from custom_transformers import (
    ZeroToNaN,
    FeatureEngineer,
    ORIGINAL_COLUMNS,
    ENGINEERED_COLUMNS,
)

# Ensure output folders exist.
os.makedirs("03_OUTPUTS/figures", exist_ok=True)
os.makedirs("03_OUTPUTS/tables", exist_ok=True)

set_config(transform_output="pandas")

TARGET = "diabetes"

X_test = pd.read_csv("01_RAW_DATA/X_test.csv")

model_rf = joblib.load("03_OUTPUTS/models/RandomForest.pkl")
model_lr = joblib.load("03_OUTPUTS/models/LogisticRegression.pkl")


def get_transformed_feature_names(pipeline, X_sample):
    """Run X through every pipeline step except the final model and return
    the resulting feature names. Forces pandas between steps so column-based
    transformers always work."""
    Xt = X_sample.copy()
    for _, step in pipeline.steps[:-1]:
        Xt = step.transform(Xt)
        if not isinstance(Xt, pd.DataFrame):
            if Xt.ndim == 1:
                Xt = Xt.reshape(1, -1)
            if Xt.shape[1] == len(ORIGINAL_COLUMNS):
                Xt = pd.DataFrame(Xt, columns=ORIGINAL_COLUMNS)
            elif Xt.shape[1] == len(ENGINEERED_COLUMNS):
                Xt = pd.DataFrame(Xt, columns=ENGINEERED_COLUMNS)
            else:
                Xt = pd.DataFrame(
                    Xt, columns=[f"f{i}" for i in range(Xt.shape[1])]
                )
    return list(Xt.columns)


# ---------------------------------------------------------------------------
# Random Forest feature importance
# ---------------------------------------------------------------------------
rf = model_rf.named_steps["model"]
feats = get_transformed_feature_names(model_rf, X_test)
rf_imp = (
    pd.DataFrame({"Feature": feats, "Importance": rf.feature_importances_})
    .sort_values("Importance", ascending=False)
)
print("Random Forest feature importance:")
print(rf_imp.to_string(index=False))
rf_imp.to_csv("03_OUTPUTS/tables/feature_importance_rf.csv", index=False)

plt.figure(figsize=(9, 6))
plt.barh(rf_imp["Feature"], rf_imp["Importance"], color="steelblue")
plt.gca().invert_yaxis()
plt.title("Random Forest feature importance")
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/feature_importance_rf.png", dpi=300)
plt.close()

# ---------------------------------------------------------------------------
# Logistic Regression coefficients
# ---------------------------------------------------------------------------
lr = model_lr.named_steps["model"]
feats_lr = get_transformed_feature_names(model_lr, X_test)
lr_df = (
    pd.DataFrame({"Feature": feats_lr, "Coefficient": lr.coef_[0]})
    .sort_values("Coefficient", ascending=False)
)
print("\nLogistic regression coefficients:")
print(lr_df.to_string(index=False))
lr_df.to_csv("03_OUTPUTS/tables/logistic_coefficients.csv", index=False)

plt.figure(figsize=(9, 6))
colors = ["green" if c > 0 else "red" for c in lr_df["Coefficient"]]
plt.barh(lr_df["Feature"], lr_df["Coefficient"], color=colors)
plt.axvline(0, color="black", linewidth=0.5)
plt.gca().invert_yaxis()
plt.title("Logistic regression coefficients")
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/logistic_coefficients.png", dpi=300)
plt.close()

# ---------------------------------------------------------------------------
# Optional SHAP analysis on the Random Forest
# ---------------------------------------------------------------------------
# Explain the output for diabetes class 1.

shap_path = "03_OUTPUTS/figures/shap_summary.png"

# Remove an old image before generating a new one.
if os.path.exists(shap_path):
    os.remove(shap_path)

try:
    import shap

except ImportError:
    print(
        "SHAP is not installed. "
        "The optional SHAP figure was skipped."
    )

else:
    # Apply every fitted pipeline step except the final model.
    X_trans = model_rf[:-1].transform(X_test)

    if not isinstance(X_trans, pd.DataFrame):
        X_trans = pd.DataFrame(
            X_trans,
            columns=feats,
            index=X_test.index
        )

    # Find the position of the diabetes class.
    class_index = list(rf.classes_).index(1)

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_trans)

    # Handle different SHAP output formats.
    if isinstance(shap_values, list):
        positive_shap = shap_values[class_index]

    else:
        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            positive_shap = shap_values[:, :, class_index]

        elif shap_values.ndim == 2:
            positive_shap = shap_values

        else:
            raise ValueError(
                f"Unexpected SHAP shape: {shap_values.shape}"
            )

    # Confirm one value per sample and feature.
    if positive_shap.shape != X_trans.shape:
        raise ValueError(
            "SHAP values do not match the transformed data: "
            f"{positive_shap.shape} versus {X_trans.shape}"
        )

    shap.summary_plot(
        positive_shap,
        X_trans,
        show=False
    )

    plt.title(
        "Random Forest SHAP summary: diabetes class"
    )

    plt.tight_layout()

    plt.savefig(
        shap_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("SHAP summary saved.")

# ---------------------------------------------------------------------------
# Dynamic interpretation (no hardcoded metrics)
# ---------------------------------------------------------------------------
# Summarise the model selected using training cross-validation.

eval_df = pd.read_csv(
    "03_OUTPUTS/tables/evaluation_summary.csv"
)

cv_df = pd.read_csv(
    "03_OUTPUTS/tables/cv_results.csv"
)

selected = cv_df.sort_values(
    "Best_CV_AUC",
    ascending=False
).iloc[0]

selected_name = selected["Model"]

selected_test = eval_df.loc[
    eval_df["Model"] == selected_name
].iloc[0]

highest_test = eval_df.sort_values(
    "AUC",
    ascending=False
).iloc[0]

top_feats = rf_imp.head(3)["Feature"].tolist()

text = (
    "DIABETES OUTCOME CLASSIFICATION\n"
    "===============================\n\n"

    f"Preferred model by training CV AUC: {selected_name}\n"
    f"  Best mean CV AUC: {selected['Best_CV_AUC']:.3f}\n\n"

    "Test performance of that model:\n"
    f"  ROC-AUC:     {selected_test['AUC']:.3f}\n"
    f"  Accuracy:    {selected_test['Accuracy']:.3f}\n"
    f"  Sensitivity: {selected_test['Sensitivity']:.3f}\n"
    f"  Specificity: {selected_test['Specificity']:.3f}\n"
    f"  Precision:   {selected_test['Precision']:.3f}\n"
    f"  F1:          {selected_test['F1']:.3f}\n\n"

    "Descriptive test-set comparison:\n"
    f"  Highest observed test ROC-AUC: "
    f"{highest_test['Model']} "
    f"({highest_test['AUC']:.3f}).\n"
    "  Small differences on one split do not establish "
    "reliable model superiority.\n\n"

    "Random Forest impurity-based importance:\n"
    f"  Top three features: {', '.join(top_feats)}.\n"
    "  Importance describes this fitted model and "
    "does not establish causation.\n\n"

    "Limitations:\n"
    "  This classifies the dataset's diabetes outcome; "
    "it is not a validated future-risk prediction tool.\n"
    "  Calibration and external validation were not assessed.\n"
    "  Test results have been inspected during project development.\n"
    "  Results are educational and do not establish clinical suitability.\n"
)

with open(
    "03_OUTPUTS/tables/model_interpretation.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(text)

print("\nInterpretation saved.")