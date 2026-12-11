
from pathlib import Path
import json

import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from threat_detector import ThreatDetector

# ==========================================================
# THREATLENS AI - FULL COMBINED DETECTOR EVALUATION
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TEST_PATH = PROJECT_DIR / "dataset" / "processed" / "test_dataset.csv"

OUTPUT_DIR = PROJECT_DIR / "documentation"

REPORT_PATH = OUTPUT_DIR / "combined_detector_evaluation.json"
CLASS_REPORT_PATH = OUTPUT_DIR / "combined_detector_class_report.csv"

CHUNK_SIZE = 100_000

print("=" * 70)
print("THREATLENS AI - FULL COMBINED DETECTOR EVALUATION")
print("=" * 70)

if not TEST_PATH.exists():
    raise FileNotFoundError(TEST_PATH)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# STEP 1 - Load both models

print("\nSTEP 1: Initializing combined detector...")

detector = ThreatDetector()

# STEP 2 - Process test dataset in chunks

print("\nSTEP 2: Evaluating original test dataset...")

actual_values = []
rf_predictions = []
anomaly_predictions = []
combined_predictions = []

class_statistics = {}

total_records = 0

for chunk_number, chunk in enumerate(
    pd.read_csv(TEST_PATH, chunksize=CHUNK_SIZE),
    start=1
):

    if "Label" not in chunk.columns:
        raise ValueError("Label column is missing.")

    actual_labels = chunk["Label"].astype(str)

    actual_attack = (actual_labels != "BENIGN").astype(int).to_numpy()

    traffic = chunk.drop(columns=["Label"])

    results = detector.predict(traffic)

    rf_attack = (
        results["random_forest_prediction"] != "BENIGN"
    ).astype(int).to_numpy()

    anomaly_flag = (
        results["isolation_forest_anomaly"]
    ).astype(int).to_numpy()

    # Suspicious if either model flags the record.
    combined_flag = (
        (rf_attack == 1) | (anomaly_flag == 1)
    ).astype(int)

    actual_values.extend(actual_attack.tolist())
    rf_predictions.extend(rf_attack.tolist())
    anomaly_predictions.extend(anomaly_flag.tolist())
    combined_predictions.extend(combined_flag.tolist())

    # Per-class statistics

    for label in actual_labels.unique():

        mask = (actual_labels == label).to_numpy()

        if label not in class_statistics:
            class_statistics[label] = {
                "support": 0,
                "rf_detected": 0,
                "anomaly_flagged": 0,
                "combined_flagged": 0,
            }

        stats = class_statistics[label]

        stats["support"] += int(mask.sum())
        stats["rf_detected"] += int(rf_attack[mask].sum())
        stats["anomaly_flagged"] += int(anomaly_flag[mask].sum())
        stats["combined_flagged"] += int(combined_flag[mask].sum())

    total_records += len(chunk)

    print(
        f"Processed chunk {chunk_number}: "
        f"{total_records:,} records"
    )

# STEP 3 - Calculate metrics

print("\nSTEP 3: Calculating evaluation metrics...")

def calculate_metrics(actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(actual, predicted, zero_division=0)
        ),
        "f1_score": float(
            f1_score(actual, predicted, zero_division=0)
        ),
        "false_positive_rate": float(fp / (fp + tn)),
    }


rf_metrics = calculate_metrics(
    actual_values,
    rf_predictions
)

anomaly_metrics = calculate_metrics(
    actual_values,
    anomaly_predictions
)

combined_metrics = calculate_metrics(
    actual_values,
    combined_predictions
)

# STEP 4 - Generate class report

print("\nSTEP 4: Generating per-class detection report...")

class_rows = []

for label, stats in sorted(class_statistics.items()):

    support = stats["support"]

    class_rows.append({
        "class": label,
        "support": support,
        "rf_detected": stats["rf_detected"],
        "anomaly_flagged": stats["anomaly_flagged"],
        "combined_flagged": stats["combined_flagged"],
        "rf_detection_rate": (
            stats["rf_detected"] / support
        ),
        "anomaly_detection_rate": (
            stats["anomaly_flagged"] / support
        ),
        "combined_detection_rate": (
            stats["combined_flagged"] / support
        ),
    })

class_df = pd.DataFrame(class_rows)

class_df.to_csv(CLASS_REPORT_PATH, index=False)

# STEP 5 - Save complete report

report = {
    "project": "ThreatLens AI",
    "evaluation_dataset": "Original CICIDS2017 test dataset",
    "total_records": total_records,
    "evaluation_methods": {
        "random_forest_only": rf_metrics,
        "isolation_forest_only": anomaly_metrics,
        "combined_suspicious_if_either_flags": combined_metrics,
    },
    "class_statistics": class_rows,
    "interpretation": (
        "Combined suspicious status means either model flagged the record. "
        "It does not mean every flagged record is a confirmed attack."
    ),
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# STEP 6 - Display results

print("\n" + "=" * 70)
print("FULL TEST DATASET - COMPARISON")
print("=" * 70)

print(f"\nTotal records: {total_records:,}")

print("\nRANDOM FOREST ONLY")
for key, value in rf_metrics.items():
    print(f"{key}: {value}")

print("\nISOLATION FOREST ONLY")
for key, value in anomaly_metrics.items():
    print(f"{key}: {value}")

print("\nCOMBINED SUSPICIOUS DETECTION")
for key, value in combined_metrics.items():
    print(f"{key}: {value}")

print("\nPER-CLASS DETECTION RESULTS")
print(class_df.to_string(index=False))

print("\nSaved files:")
print(REPORT_PATH)
print(CLASS_REPORT_PATH)

print("\nFULL COMBINED DETECTOR EVALUATION COMPLETED!")
