
import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path("dataset/processed/model_dataset.csv")
REPORT_DIR = Path("documentation")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("THREATLENS AI - VERIFIED FEATURE ANALYSIS")
print("=" * 65)

columns = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()
feature_names = [c for c in columns if c != "Label"]
n_features = len(feature_names)

class_counts = {}

global_min = np.full(n_features, np.inf)
global_max = np.full(n_features, -np.inf)

total_count = np.zeros(n_features, dtype=np.int64)
global_mean = np.zeros(n_features, dtype=np.float64)
global_m2 = np.zeros(n_features, dtype=np.float64)

total_rows = 0

for chunk_number, chunk in enumerate(
    pd.read_csv(DATA_PATH, chunksize=100000),
    start=1
):
    print(f"Processing chunk {chunk_number}...")

    total_rows += len(chunk)

    for label, count in chunk["Label"].value_counts().items():
        class_counts[label] = class_counts.get(label, 0) + int(count)

    features = chunk[feature_names].apply(
        pd.to_numeric, errors="coerce"
    )

    values = features.to_numpy(dtype=np.float64)

    batch_count = np.sum(np.isfinite(values), axis=0)
    batch_mean = np.nanmean(values, axis=0)
    batch_m2 = np.nansum(
        (values - batch_mean) ** 2,
        axis=0
    )

    batch_min = np.nanmin(values, axis=0)
    batch_max = np.nanmax(values, axis=0)

    global_min = np.minimum(global_min, batch_min)
    global_max = np.maximum(global_max, batch_max)

    # Stable parallel variance merge
    combined_count = total_count + batch_count
    delta = batch_mean - global_mean

    valid = combined_count > 0

    global_m2[valid] += (
        batch_m2[valid]
        + delta[valid] ** 2
        * total_count[valid]
        * batch_count[valid]
        / combined_count[valid]
    )

    global_mean[valid] += (
        delta[valid]
        * batch_count[valid]
        / combined_count[valid]
    )

    total_count = combined_count

variance = np.divide(
    global_m2,
    total_count,
    out=np.zeros(n_features),
    where=total_count > 0
)

class_distribution = pd.DataFrame([
    {
        "Label": label,
        "Count": count,
        "Percentage": round(count / total_rows * 100, 4)
    }
    for label, count in class_counts.items()
]).sort_values("Count", ascending=False)

feature_report = pd.DataFrame({
    "Feature": feature_names,
    "Minimum": global_min,
    "Maximum": global_max,
    "Mean": global_mean,
    "Variance": variance,
    "Missing_Count": total_rows - total_count,
    "Constant": global_min == global_max
})

constant_features = feature_report[
    feature_report["Constant"]
]["Feature"].tolist()

print("\n" + "=" * 65)
print("DATASET SUMMARY")
print("=" * 65)
print(f"Total rows: {total_rows:,}")
print(f"Total features: {n_features}")
print(f"Total classes: {len(class_counts)}")

print("\nCLASS DISTRIBUTION")
print(class_distribution.to_string(index=False))

print("\nVERIFIED CONSTANT FEATURES")
print("-" * 65)

if constant_features:
    for feature in constant_features:
        print(feature)
else:
    print("No constant features detected.")

print("\nLOWEST VARIANCE FEATURES")
print("-" * 65)

print(
    feature_report.sort_values("Variance")
    [["Feature", "Variance"]]
    .head(10)
    .to_string(index=False)
)

class_distribution.to_csv(
    REPORT_DIR / "class_distribution_report.csv",
    index=False
)

feature_report.to_csv(
    REPORT_DIR / "feature_statistics.csv",
    index=False
)

print("\nReports updated successfully.")
print("FEATURE ANALYSIS COMPLETED!")
