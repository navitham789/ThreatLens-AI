
from pathlib import Path
import pandas as pd

DATASET_DIR = Path("dataset/raw/cicids2017")

csv_files = list(DATASET_DIR.rglob("*.csv"))

print("=" * 60)
print("THREATLENS AI - CICIDS2017 DATASET INSPECTION")
print("=" * 60)

print(f"\nTotal CSV files found: {len(csv_files)}")

for file in sorted(csv_files):
    print("\n" + "-" * 60)
    print(f"FILE: {file.name}")

    try:
        # Read only 5 rows to avoid loading huge files into memory
        df = pd.read_csv(file, nrows=5, low_memory=False)

        # Remove unwanted spaces from column names
        df.columns = df.columns.str.strip()

        print(f"Columns count: {len(df.columns)}")
        print("\nColumn names:")
        print(df.columns.tolist())

        if "Label" in df.columns:
            print("\nSample attack labels:")
            print(df["Label"].value_counts().to_string())
        else:
            print("\nWARNING: Label column not found!")

        print("\nFirst 2 records:")
        print(df.head(2).to_string(index=False))

    except Exception as error:
        print(f"ERROR: {error}")

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)
