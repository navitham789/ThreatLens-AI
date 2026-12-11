
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(
    "ml_models/saved_models/isolation_forest_model.pkl"
)

TEST_PATH = Path(
    "dataset/processed/test_dataset.csv"
)

OUTPUT_PATH = Path(
    "documentation/isolation_forest_score_analysis.csv"
)

CHUNK_SIZE = 100_000

print("=" * 70)
print("THREATLENS AI - ISOLATION FOREST SCORE ANALYSIS")
print("=" * 70)

# 1. Load model

print("\nLoading Isolation Forest model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")
print("Model decision threshold:", model.offset_)

# 2. Collect scores for each class

scores_by_class = {}
total_processed = 0

print("\nAnalysing test dataset...")

for chunk in pd.read_csv(
    TEST_PATH,
    chunksize=CHUNK_SIZE
):

    labels = chunk["Label"].astype(str).str.strip()

    features = chunk.drop(columns=["Label"]).astype(
        np.float32
    )

    scores = model.decision_function(features)

    predictions = scores < 0

    for label in labels.unique():

        mask = labels.to_numpy() == label

        class_scores = scores[mask]

        if label not in scores_by_class:
            scores_by_class[label] = []

        scores_by_class[label].append(class_scores)

    total_processed += len(chunk)

    print(
        f"Processed: {total_processed:,} records"
    )

# 3. Calculate score distributions

print("\nANOMALY SCORE DISTRIBUTION")
print("-" * 70)

results = []

for label, score_chunks in scores_by_class.items():

    values = np.concatenate(score_chunks)

    results.append({
        "Class": label,
        "Records": len(values),
        "Mean Score": np.mean(values),
        "Median Score": np.median(values),
        "Minimum Score": np.min(values),
        "Maximum Score": np.max(values),
        "1st Percentile": np.percentile(values, 1),
        "5th Percentile": np.percentile(values, 5),
        "10th Percentile": np.percentile(values, 10),
        "25th Percentile": np.percentile(values, 25),
        "75th Percentile": np.percentile(values, 75),
        "90th Percentile": np.percentile(values, 90),
        "95th Percentile": np.percentile(values, 95),
        "99th Percentile": np.percentile(values, 99),
        "Flagged Anomalies": int(np.sum(values < 0)),
        "Detection Rate": np.mean(values < 0)
    })

report = pd.DataFrame(results)

report = report.sort_values(
    "Median Score",
    ascending=True
)

print(
    report.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# 4. Save analysis

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

report.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nReport saved:")
print(OUTPUT_PATH)

print("\nISOLATION FOREST SCORE ANALYSIS COMPLETED!")
