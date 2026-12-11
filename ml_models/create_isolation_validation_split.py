
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ==========================================================
# THREATLENS AI - ISOLATION FOREST VALIDATION SPLIT
# ==========================================================

DATA_PATH = Path("dataset/processed/train_dataset.csv")
OUTPUT_DIR = Path("dataset/processed")

TRAIN_OUTPUT = OUTPUT_DIR / "isolation_train_dataset.csv"
VALIDATION_OUTPUT = OUTPUT_DIR / "isolation_validation_dataset.csv"

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

print("=" * 70)
print("THREATLENS AI - ISOLATION FOREST VALIDATION SPLIT")
print("=" * 70)

# STEP 1 - Check source dataset

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

print("\nSTEP 1: Loading existing training dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Total records: {len(df):,}")

if "Label" not in df.columns:
    raise ValueError("Label column is missing.")

if df["Label"].isna().any():
    raise ValueError("Missing labels found.")

# STEP 2 - Generate duplicate group fingerprints

print("\nSTEP 2: Generating duplicate group fingerprints...")

hashes = pd.util.hash_pandas_object(
    df.astype(str),
    index=False,
    categorize=True
)

groups = hashes.to_numpy()

print(f"Total unique groups: {len(set(groups)):,}")

# STEP 3 - Split by groups

print("\nSTEP 3: Creating training and validation partitions...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE
)

train_indices, validation_indices = next(
    splitter.split(df, groups=groups)
)

train_df = df.iloc[train_indices].copy()
validation_df = df.iloc[validation_indices].copy()

train_groups = set(groups[train_indices])
validation_groups = set(groups[validation_indices])

# STEP 4 - Verify no duplicate group overlap

overlap = train_groups.intersection(validation_groups)

if overlap:
    raise RuntimeError(
        f"Duplicate leakage detected: {len(overlap)} groups"
    )

print("Duplicate group verification passed.")
print(f"Overlapping groups: {len(overlap)}")

# STEP 5 - Verify all classes are represented

all_classes = set(df["Label"].unique())

if set(train_df["Label"].unique()) != all_classes:
    raise RuntimeError("Some classes are missing from training partition.")

if set(validation_df["Label"].unique()) != all_classes:
    raise RuntimeError("Some classes are missing from validation partition.")

# STEP 6 - Save separate datasets

print("\nSTEP 4: Saving Isolation Forest datasets...")

train_df.to_csv(TRAIN_OUTPUT, index=False)
validation_df.to_csv(VALIDATION_OUTPUT, index=False)

# STEP 7 - Display results

print("\n" + "=" * 70)
print("VALIDATION SPLIT RESULTS")
print("=" * 70)

print(f"Original training records: {len(df):,}")
print(f"Isolation training records: {len(train_df):,}")
print(f"Validation records: {len(validation_df):,}")

print(
    f"Training percentage: "
    f"{len(train_df) / len(df) * 100:.2f}%"
)

print(
    f"Validation percentage: "
    f"{len(validation_df) / len(df) * 100:.2f}%"
)

print(f"Training unique groups: {len(train_groups):,}")
print(f"Validation unique groups: {len(validation_groups):,}")
print(f"Overlapping groups: {len(overlap)}")

print("\nTRAINING CLASS DISTRIBUTION")
print(train_df["Label"].value_counts().to_string())

print("\nVALIDATION CLASS DISTRIBUTION")
print(validation_df["Label"].value_counts().to_string())

print("\nSaved files:")
print(TRAIN_OUTPUT)
print(VALIDATION_OUTPUT)

print("\nISOLATION FOREST VALIDATION SPLIT COMPLETED!")
