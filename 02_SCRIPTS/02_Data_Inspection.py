# SCRIPT 02: Inspect raw data

import pandas as pd

df = pd.read_csv("01_RAW_DATA/diabetes.csv")
print(f"Data loaded: {df.shape}")

print("\nFirst 5 rows:")
print(df.head())

print("\nLast 5 rows:")
print(df.tail())

print("\nColumn names:", df.columns.tolist())
print("\nData types:\n", df.dtypes)
print("\nSummary statistics:\n", df.describe())

print("\nTarget distribution:")
print(df["diabetes"].value_counts())
print(f"Positive rate: {df['diabetes'].mean():.2%}")

# Zeros that should probably be NaN
ZERO_COLS = ["glucose", "pressure", "triceps", "insulin", "mass"]
print("\nZero counts in biologically implausible columns:")
for c in ZERO_COLS:
    print(f"  {c}: {(df[c] == 0).sum()}")

print("\nMissing values (NaN):")
print(df.isnull().sum())