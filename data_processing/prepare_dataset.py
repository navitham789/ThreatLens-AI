from pathlib import Path
from collections import Counter

import pandas as pd

# --------------------------------------------------
# THREATLENS AI - ML DATASET PREPARATION
# --------------------------------------------------

PROCESSED_DIR = Path("dataset/processed")

OUTPUT_FILE = PROCESSED_DIR / "model_dataset.csv"
REPORT_FILE = PROCESSED_DIR / "class_distribution.csv"

CHUNK_SIZE = 50_000

csv_files = sorted(
    PROCESSED_DIR.glob("*_cleaned.csv")
)

if not csv_files:
    raise FileNotFoundError("No cleaned CSV files found!")

# Standardize attack label names.
LABEL_MAP = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS Hulk",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "DoS GoldenEye": "DoS GoldenEye",
    "FTP-Patator": "FTP-Patator",
    "SSH-Patator": "SSH-Patator",
    "DoS slowloris": "DoS slowloris",
    "DoS Slowhttptest": "DoS Slowhttptest",
    "Bot": "Bot",
    "Web Attack - Brute Force": "Web Attack - Brute Force",
    "Web Attack - XSS": "Web Attack - XSS",
    "Infiltration": "Infiltration",
    "Web Attack - Sql Injection": "Web Attack - SQL Injection",
    "Heartbleed": "Heartbleed",
}

label_counts = Counter()
total_rows = 0
first_chunk = True
reference_columns = None

# Start fresh.
if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

print("=" * 70)
print("THREATLENS AI - ML DATASET PREPARATION")
print("=" * 70)

for file_index, input_file in enumerate(csv_files, start=1):

    print(f"\n[{file_index}/{len(csv_files)}] Reading: {input_file.name}")

    for chunk in pd.read_csv(
        input_file,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            raise ValueError(
                f"Label column missing in {input_file.name}"
            )

        # Normalize label whitespace.
        chunk["Label"] = (
            chunk["Label"]
            .astype(str)
            .str.strip()
        )

        # Convert known labels into standardized names.
        unknown_labels = set(chunk["Label"].unique()) - set(LABEL_MAP)

        if unknown_labels:
            raise ValueError(
                f"Unexpected labels found: {unknown_labels}"
            )

        chunk["Label"] = chunk["Label"].map(LABEL_MAP)

        # Verify consistent column order.
        if reference_columns is None:
            reference_columns = list(chunk.columns)

        elif list(chunk.columns) != reference_columns:
            raise ValueError(
                f"Column mismatch in {input_file.name}"
            )

        # Count labels.
        label_counts.update(
            chunk["Label"].value_counts().to_dict()
        )

        # Append records to combined dataset.
        chunk.to_csv(
            OUTPUT_FILE,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False
        total_rows += len(chunk)

    print(f"  Total combined records: {total_rows:,}")


# --------------------------------------------------
# SAVE CLASS DISTRIBUTION REPORT
# --------------------------------------------------

distribution = pd.DataFrame(
    [
        {
            "Attack_Label": label,
            "Record_Count": count,
            "Percentage": round(
                (count / total_rows) * 100, 4
            )
        }
        for label, count in label_counts.most_common()
    ]
)

distribution.to_csv(REPORT_FILE, index=False)

print("\n" + "=" * 70)
print("ML DATASET PREPARATION RESULTS")
print("=" * 70)

print(f"Source files: {len(csv_files)}")
print(f"Total records: {total_rows:,}")
print(f"Total features: {len(reference_columns) - 1}")
print(f"Total columns: {len(reference_columns)}")
print(f"Attack categories: {len(label_counts)}")

print("\nCLASS DISTRIBUTION:")

for label, count in label_counts.most_common():
    percentage = (count / total_rows) * 100
    print(
        f"{label}: {count:,} ({percentage:.4f}%)"
    )

print(f"\nCombined dataset: {OUTPUT_FILE}")
print(f"Class report: {REPORT_FILE}")

print("\nML DATASET PREPARATION COMPLETED!")
print("=" * 70)