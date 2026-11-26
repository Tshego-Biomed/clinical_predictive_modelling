# SCRIPT 05: Feature engineering (reference only).
# The models use these features inside the pipeline.
# This script produces a reference CSV and a feature score plot.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_classif

ZERO_AS_NAN = ["glucose", "pressure", "triceps", "insulin", "mass"]
TARGET = "diabetes"

X_train = pd.read_csv("01_RAW_DATA/X_train.csv")
y_train = pd.read_csv("01_RAW_DATA/y_train.csv")[TARGET]

# For exploration only: impute the whole training set with medians.
X = X_train.copy()
for c in ZERO_AS_NAN:
    X[c] = X[c].fillna(X[c].median())

# Ratio features
X["glucose_bmi_ratio"] = X["glucose"] / X["mass"]
X["age_glucose_ratio"] = X["age"] / X["glucose"]

# Save a reference copy (not used in training)
X_ref = X.copy()
X_ref[TARGET] = y_train.values
X_ref.to_csv("03_OUTPUTS/tables/engineered_reference.csv", index=False)

# Feature scores
selector = SelectKBest(f_classif, k="all")
selector.fit(X, y_train)
scores = pd.DataFrame({
    "Feature": X.columns,
    "Score": selector.scores_,
}).sort_values("Score", ascending=False)
print(scores)

plt.figure(figsize=(10, 6))
sns.barplot(x="Score", y="Feature", data=scores, palette="viridis")
plt.title("ANOVA F-score per feature")
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/feature_scores.png", dpi=300)
plt.close()

print("\nReference engineered dataset and plot saved.")