
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

DATASET_DIR = Path("dataset/raw/cicids2017")

csv_files = sorted(DATASET_DIR.rglob("*.csv"))

label_counts = Counter()
total_rows = 0
missing_counts = Counter()
infinite_counts = Counter()

print("=" * 65)
print("THREATLENS AI - FULL DATASET ANALYSIS")
print("=" * 65)

for file in csv_files:
    print(f"\nAnalyzing: {file.name}")

    file_rows = 0

    for chunk in pd.read_csv(
        file,
        chunksize=100_000,
        low_memory=False
    ):
        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            print("WARNING: Label column missing!")
            continue

        chunk["Label"] = chunk["Label"].astype(str).str.strip()

        label_counts.update(chunk["Label"].value_counts().to_dict())

        missing = chunk.isna().sum()
        for column, count in missing.items():
            missing_counts[column] += int(count)

        numeric = chunk.select_dtypes(include="number")
        infinite = np.isinf(numeric).sum()

        for column, count in infinite.items():
            infinite_counts[column] += int(count)

        rows = len(chunk)
        file_rows += rows
        total_rows += rows

    print(f"Rows processed: {file_rows:,}")

print("\n" + "=" * 65)
print("ANALYSIS RESULTS")
print("=" * 65)

print(f"\nTotal CSV files: {len(csv_files)}")
print(f"Total records: {total_rows:,}")

print("\nATTACK LABEL DISTRIBUTION:")
for label, count in label_counts.most_common():
    print(f"{label}: {count:,}")

print("\nMISSING VALUES:")
missing_total = sum(missing_counts.values())
print(f"Total missing cells: {missing_total:,}")

for column, count in missing_counts.most_common(15):
    if count > 0:
        print(f"{column}: {count:,}")

print("\nINFINITE VALUES:")
infinite_total = sum(infinite_counts.values())
print(f"Total infinite cells: {infinite_total:,}")

for column, count in infinite_counts.most_common(15):
    if count > 0:
        print(f"{column}: {count:,}")

print("\n" + "=" * 65)
print("FULL DATASET ANALYSIS COMPLETED")
print("=" * 65)
