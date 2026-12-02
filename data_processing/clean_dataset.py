from pathlib import Path
import json

import numpy as np
import pandas as pd

# --------------------------------------------------
# THREATLENS AI - DATA CLEANING
# --------------------------------------------------

RAW_DIR = Path("dataset/raw/cicids2017")
PROCESSED_DIR = Path("dataset/processed")

CHUNK_SIZE = 50_000

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(RAW_DIR.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found inside: {RAW_DIR.resolve()}"
    )

report = []

print("=" * 70)
print("THREATLENS AI - CICIDS2017 DATA CLEANING")
print("=" * 70)

for file_index, input_file in enumerate(csv_files, start=1):

    output_file = PROCESSED_DIR / f"{input_file.stem}_cleaned.csv"

    print(f"\n[{file_index}/{len(csv_files)}] Processing: {input_file.name}")

    # Remove an old output file so this run starts fresh.
    if output_file.exists():
        output_file.unlink()

    total_before = 0
    total_after = 0
    missing_removed = 0
    duplicate_removed = 0
    invalid_labels_removed = 0
    first_chunk = True

    try:
        reader = pd.read_csv(
            input_file,
            chunksize=CHUNK_SIZE,
            low_memory=False,
            encoding="utf-8"
        )

        for chunk_number, chunk in enumerate(reader, start=1):

            # 1. Clean column names.
            chunk.columns = chunk.columns.str.strip()

            if "Label" not in chunk.columns:
                raise ValueError(
                    f"'Label' column missing in {input_file.name}"
                )

            total_before += len(chunk)

            # 2. Clean label text.
            chunk["Label"] = (
                chunk["Label"]
                .astype("string")
                .str.strip()
                .str.replace("\ufffd", "-", regex=False)
            )

            # 3. Convert every feature column to numeric.
            feature_columns = [
                column for column in chunk.columns
                if column != "Label"
            ]

            for column in feature_columns:
                chunk[column] = pd.to_numeric(
                    chunk[column],
                    errors="coerce"
                )

            # 4. Convert infinite values into missing values.
            chunk[feature_columns] = chunk[
                feature_columns
            ].replace([np.inf, -np.inf], np.nan)

            # 5. Remove rows with missing feature values or labels.
            valid_mask = (
                chunk[feature_columns].notna().all(axis=1)
                & chunk["Label"].notna()
                & chunk["Label"].ne("")
            )

            valid_chunk = chunk.loc[valid_mask].copy()

            removed_missing = len(chunk) - len(valid_chunk)
            missing_removed += removed_missing

            # 6. Remove exact duplicates within this chunk.
            before_deduplication = len(valid_chunk)

            valid_chunk = valid_chunk.drop_duplicates()

            removed_duplicates = (
                before_deduplication - len(valid_chunk)
            )
            duplicate_removed += removed_duplicates

            # 7. Save cleaned data.
            if not valid_chunk.empty:
                valid_chunk.to_csv(
                    output_file,
                    mode="w" if first_chunk else "a",
                    header=first_chunk,
                    index=False
                )
                first_chunk = False

                total_after += len(valid_chunk)

            if chunk_number % 10 == 0:
                print(
                    f"  Processed chunks: {chunk_number} | "
                    f"Rows read: {total_before:,}"
                )

    except Exception as error:
        print(f"\nERROR while processing {input_file.name}: {error}")
        raise

    if first_chunk:
        print("WARNING: No valid rows were saved for this file.")

    print(f"  Original rows: {total_before:,}")
    print(f"  Cleaned rows:  {total_after:,}")
    print(f"  Rows removed for invalid values: {missing_removed:,}")
    print(f"  Duplicate rows removed within chunks: {duplicate_removed:,}")
    print(f"  Saved to: {output_file}")

    report.append({
        "file": input_file.name,
        "original_rows": total_before,
        "cleaned_rows": total_after,
        "invalid_rows_removed": missing_removed,
        "duplicates_removed_within_chunks": duplicate_removed,
        "output_file": output_file.name
    })


# --------------------------------------------------
# SAVE CLEANING REPORT
# --------------------------------------------------

report_file = PROCESSED_DIR / "cleaning_report.json"

with open(report_file, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

total_original = sum(item["original_rows"] for item in report)
total_cleaned = sum(item["cleaned_rows"] for item in report)
total_invalid = sum(item["invalid_rows_removed"] for item in report)
total_duplicates = sum(
    item["duplicates_removed_within_chunks"] for item in report
)

print("\n" + "=" * 70)
print("CLEANING SUMMARY")
print("=" * 70)

print(f"CSV files processed: {len(report)}")
print(f"Original records: {total_original:,}")
print(f"Cleaned records: {total_cleaned:,}")
print(f"Rows removed for invalid values: {total_invalid:,}")
print(f"Duplicate rows removed within chunks: {total_duplicates:,}")

print(f"\nCleaned files folder: {PROCESSED_DIR}")
print(f"Cleaning report: {report_file}")

print("\nDATA CLEANING COMPLETED!")
print("=" * 70)