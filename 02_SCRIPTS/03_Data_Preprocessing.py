# SCRIPT 03: Replace implausible zeros with NaN, then split.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

ZERO_AS_NAN = ["glucose", "pressure", "triceps", "insulin", "mass"]
TARGET = "diabetes"
RANDOM_STATE = 42

df = pd.read_csv("01_RAW_DATA/diabetes.csv")
print(f"Data loaded: {df.shape}")

# Only treat 0 as missing in these columns.
# Zero is valid elsewhere (e.g. pregnant=0).
for col in ZERO_AS_NAN:
    n = (df[col] == 0).sum()
    df[col] = df[col].replace(0, np.nan)
    print(f"Replaced {n} zeros with NaN in '{col}'")

print("\nMissing values after replacement:")
print(df.isnull().sum())

X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"\nTrain: {X_train.shape}  Test: {X_test.shape}")
print(f"Train positive rate: {y_train.mean():.2%}")
print(f"Test  positive rate: {y_test.mean():.2%}")

# Save the split with NaN preserved.
# Imputation, engineering and scaling happen inside the pipeline.
X_train.to_csv("01_RAW_DATA/X_train.csv", index=False)
X_test.to_csv("01_RAW_DATA/X_test.csv", index=False)
y_train.to_csv("01_RAW_DATA/y_train.csv", index=False, header=[TARGET])
y_test.to_csv("01_RAW_DATA/y_test.csv", index=False, header=[TARGET])

print("\nSaved split to 01_RAW_DATA/")