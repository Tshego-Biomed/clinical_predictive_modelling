# SCRIPT 04: EDA on the training split

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

X_train = pd.read_csv("01_RAW_DATA/X_train.csv")
y_train = pd.read_csv("01_RAW_DATA/y_train.csv")
df = X_train.copy()
df["diabetes"] = y_train.values

features = ["pregnant", "glucose", "pressure", "triceps",
            "insulin", "mass", "pedigree", "age"]

# Univariate
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, f in zip(axes.flatten(), features):
    ax.hist(df[f].dropna(), bins=30, color="steelblue", edgecolor="black", alpha=0.8)
    ax.set_title(f"Distribution of {f}")
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/feature_distributions.png", dpi=300)
plt.close()

# Bivariate
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, f in zip(axes.flatten(), features):
    sns.boxplot(x="diabetes", y=f, data=df, ax=ax)
    ax.set_title(f"{f} by diabetes")
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/boxplots_by_outcome.png", dpi=300)
plt.close()

# Correlation heatmap (skip NaN pairwise)
plt.figure(figsize=(10, 8))
sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm",
            center=0, fmt=".2f", square=True)
plt.title("Feature correlation matrix (training set)")
plt.tight_layout()
plt.savefig("03_OUTPUTS/figures/correlation_heatmap.png", dpi=300)
plt.close()

print("EDA figures saved to 03_OUTPUTS/figures/")

# Summary by outcome
summary = df.groupby("diabetes")[features].mean()
summary.to_csv("03_OUTPUTS/tables/summary_by_outcome.csv")
print("\nMean values by outcome:")
print(summary)