from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("dataset/processed")
CHUNK_SIZE = 50_000

csv_files = sorted(PROCESSED_DIR.glob("*_cleaned.csv"))

if not csv_files:
    raise FileNotFoundError("No cleaned CSV files found!")

total_rows = 0
missing_counts = Counter()
infinite_counts = Counter()
label_counts = Counter()
reference_columns = None

print("=" * 70)
print("THREATLENS AI - CLEANED DATASET VERIFICATION")
print("=" * 70)

for index, file in enumerate(csv_files, start=1):

    print(f"\n[{index}/{len(csv_files)}] Checking: {file.name}")

    file_rows = 0
    file_missing = 0
    file_infinite = 0

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        if reference_columns is None:
            reference_columns = list(chunk.columns)

        elif list(chunk.columns) != reference_columns:
            raise ValueError(
                f"Column mismatch detected in {file.name}"
            )

        if "Label" not in chunk.columns:
            raise ValueError(f"Label missing in {file.name}")

        chunk["Label"] = chunk["Label"].astype(str).str.strip()

        label_counts.update(chunk["Label"].value_counts().to_dict())

        numeric = chunk.select_dtypes(include="number")

        missing = chunk.isna().sum()
        infinite = np.isinf(numeric).sum()

        for column, count in missing.items():
            missing_counts[column] += int(count)
            file_missing += int(count)

        for column, count in infinite.items():
            infinite_counts[column] += int(count)
            file_infinite += int(count)

        file_rows += len(chunk)
        total_rows += len(chunk)

    print(f"  Records: {file_rows:,}")
    print(f"  Missing cells: {file_missing:,}")
    print(f"  Infinite cells: {file_infinite:,}")

print("\n" + "=" * 70)
print("FINAL VERIFICATION RESULTS")
print("=" * 70)

print(f"\nCleaned CSV files: {len(csv_files)}")
print(f"Total records: {total_rows:,}")
print(f"Total columns: {len(reference_columns)}")

print("\nMISSING VALUES:")
missing_total = sum(missing_counts.values())
print(f"Total: {missing_total:,}")

print("\nINFINITE VALUES:")
infinite_total = sum(infinite_counts.values())
print(f"Total: {infinite_total:,}")

print("\nATTACK LABEL DISTRIBUTION:")
for label, count in label_counts.most_common():
    print(f"{label}: {count:,}")

print("\nVERIFICATION STATUS:")

if missing_total == 0 and infinite_total == 0:
    print("PASS: No missing or infinite values detected.")
else:
    print("CHECK REQUIRED: Some invalid values remain.")

if len(csv_files) == 8:
    print("PASS: All 8 cleaned CSV files are present.")
else:
    print("CHECK REQUIRED: Expected 8 cleaned CSV files.")

print("\nCLEANED DATASET VERIFICATION COMPLETED!")
print("=" * 70)