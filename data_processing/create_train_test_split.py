
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA_PATH = Path("dataset/processed/model_dataset.csv")
DB_PATH = Path("dataset/processed/model_group_audit.sqlite")
OUTPUT_DIR = Path("dataset/processed")

TRAIN_PATH = OUTPUT_DIR / "train_dataset.csv"
TEST_PATH = OUTPUT_DIR / "test_dataset.csv"

TEST_SIZE = 0.20
RANDOM_STATE = 42
CHUNK_SIZE = 100000

CONSTANT_FEATURES = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]

print("=" * 65)
print("THREATLENS AI - LEAKAGE-SAFE DATASET SPLIT")
print("=" * 65)

if not DATA_PATH.exists() or not DB_PATH.exists():
    raise FileNotFoundError("Model dataset or group audit database missing.")

# Load unique group information
connection = sqlite3.connect(DB_PATH)

group_data = pd.read_sql_query(
    "SELECT row_hash, label FROM records",
    connection
)

connection.close()

print(f"\nUnique groups loaded: {len(group_data):,}")

# Read model dataset
print("\nLoading model dataset...")
df = pd.read_csv(DATA_PATH)

print(f"Rows loaded: {len(df):,}")

# Validate labels against audit database
if df["Label"].isna().any():
    raise ValueError("Missing labels detected.")

# Recreate the exact audit fingerprints
hashes = pd.util.hash_pandas_object(
    df.astype(str),
    index=False,
    categorize=True
)

df["_group_hash"] = hashes.map(
    lambda value: format(int(value), "016x")
)

# Verify every row has a matching group and label
group_map = group_data.set_index("row_hash")["label"]

mapped_labels = df["_group_hash"].map(group_map)

if mapped_labels.isna().any():
    raise ValueError("Some rows have no matching duplicate group.")

if not (mapped_labels.to_numpy() == df["Label"].to_numpy()).all():
    raise ValueError("Label mismatch detected in duplicate groups.")

print("Duplicate fingerprints verified.")

# Remove constant features from model inputs only
missing_features = [
    feature for feature in CONSTANT_FEATURES
    if feature not in df.columns
]

if missing_features:
    raise ValueError(f"Constant features missing: {missing_features}")

df = df.drop(columns=CONSTANT_FEATURES)

print(f"Features retained: {len(df.columns) - 2}")

# Split unique groups, not individual rows
unique_groups = group_data["row_hash"].to_numpy()

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_group_idx, test_group_idx = next(
    splitter.split(unique_groups, groups=unique_groups)
)

train_groups = set(unique_groups[train_group_idx])
test_groups = set(unique_groups[test_group_idx])

train_df = df[df["_group_hash"].isin(train_groups)].copy()
test_df = df[df["_group_hash"].isin(test_groups)].copy()

# Verify no overlap
overlap = train_groups.intersection(test_groups)

if overlap:
    raise RuntimeError("Duplicate leakage detected!")

train_df.drop(columns=["_group_hash"], inplace=True)
test_df.drop(columns=["_group_hash"], inplace=True)

# Save outputs
train_df.to_csv(TRAIN_PATH, index=False)
test_df.to_csv(TEST_PATH, index=False)

print("\n" + "=" * 65)
print("TRAIN / TEST SPLIT RESULTS")
print("=" * 65)

print(f"Training rows: {len(train_df):,}")
print(f"Testing rows: {len(test_df):,}")
print(f"Training percentage: {len(train_df) / len(df) * 100:.2f}%")
print(f"Testing percentage: {len(test_df) / len(df) * 100:.2f}%")
print(f"Training unique groups: {len(train_groups):,}")
print(f"Testing unique groups: {len(test_groups):,}")
print(f"Overlapping groups: {len(overlap)}")

print("\nCLASS DISTRIBUTION - TRAIN")
print(train_df["Label"].value_counts().to_string())

print("\nCLASS DISTRIBUTION - TEST")
print(test_df["Label"].value_counts().to_string())

print("\nSaved:")
print(TRAIN_PATH)
print(TEST_PATH)

print("\nLEAKAGE-SAFE SPLIT COMPLETED!")
