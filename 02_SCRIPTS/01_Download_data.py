# SCRIPT 01: Download raw data and set up folders

import os
import pandas as pd

FOLDERS = [
    "01_RAW_DATA",
    "02_SCRIPTS",
    "03_OUTPUTS",
    "03_OUTPUTS/figures",
    "03_OUTPUTS/tables",
    "03_OUTPUTS/models",
]

for folder in FOLDERS:
    os.makedirs(folder, exist_ok=True)
    print(f"Ensured folder exists: {folder}")

URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/"
    "master/pima-indians-diabetes.data.csv"
)

COLUMNS = [
    "pregnant", "glucose", "pressure", "triceps",
    "insulin", "mass", "pedigree", "age", "diabetes",
]

df = pd.read_csv(URL, names=COLUMNS)
print(f"Data downloaded: {df.shape}")

df.to_csv("01_RAW_DATA/diabetes.csv", index=False)
print("Saved to 01_RAW_DATA/diabetes.csv")

print("\nFirst 5 rows:")
print(df.head())