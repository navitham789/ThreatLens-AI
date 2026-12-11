
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


# ==========================================================
# THREATLENS AI - ISOLATION FOREST ANOMALY DETECTION
# ==========================================================

TRAIN_PATH = Path("dataset/processed/train_dataset.csv")
TEST_PATH = Path("dataset/processed/test_dataset.csv")

MODEL_DIR = Path("ml_models/saved_models")
MODEL_PATH = MODEL_DIR / "isolation_forest_model.pkl"

OUTPUT_DIR = Path("documentation")
MATRIX_PATH = OUTPUT_DIR / "isolation_forest_confusion_matrix.csv"
REPORT_PATH = OUTPUT_DIR / "isolation_forest_report.json"

SAMPLE_SIZE = 100_000
CHUNK_SIZE = 100_000
RANDOM_STATE = 42

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RANDOM_STATE)

print("=" * 70)
print("THREATLENS AI - ISOLATION FOREST ANOMALY DETECTION")
print("=" * 70)


# ==========================================================
# STEP 1 - CHECK DATASET FILES
# ==========================================================

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Testing file not found: {TEST_PATH}")

print("\nSTEP 1: DATASET VERIFICATION")
print("-" * 70)
print("Training dataset:", TRAIN_PATH)
print("Testing dataset:", TEST_PATH)


# ==========================================================
# STEP 2 - COLLECT NORMAL TRAINING RECORDS
# Reservoir sampling keeps a uniform random sample without
# loading the complete training dataset into memory.
# ==========================================================

print("\nSTEP 2: COLLECTING BENIGN TRAINING DATA")
print("-" * 70)

sample_df = pd.DataFrame()
total_benign_rows = 0
chunk_number = 0

for chunk in pd.read_csv(
    TRAIN_PATH,
    chunksize=CHUNK_SIZE
):

    chunk_number += 1

    chunk["Label"] = chunk["Label"].astype(str).str.strip()

    benign_chunk = chunk.loc[
        chunk["Label"] == "BENIGN"
    ].copy()

    total_benign_rows += len(benign_chunk)

    if benign_chunk.empty:
        continue

    benign_chunk["_random_key"] = rng.random(
        len(benign_chunk)
    )

    candidates = pd.concat(
        [sample_df, benign_chunk],
        ignore_index=True
    )

    if len(candidates) > SAMPLE_SIZE:
        sample_df = candidates.nsmallest(
            SAMPLE_SIZE,
            "_random_key"
        ).reset_index(drop=True)
    else:
        sample_df = candidates

    print(
        f"Processed chunk {chunk_number} | "
        f"BENIGN records found: {total_benign_rows:,} | "
        f"Sample retained: {len(sample_df):,}"
    )

if sample_df.empty:
    raise ValueError("No BENIGN training records were found.")

feature_columns = [
    column
    for column in sample_df.columns
    if column not in ["Label", "_random_key"]
]

X_train = (
    sample_df[feature_columns]
    .astype(np.float32)
)

print("\nBENIGN TRAINING SUMMARY")
print("Total BENIGN records:", f"{total_benign_rows:,}")
print("Records selected:", f"{len(X_train):,}")
print("Number of features:", len(feature_columns))


# ==========================================================
# STEP 3 - BUILD ISOLATION FOREST MODEL
# ==========================================================

print("\nSTEP 3: BUILDING ISOLATION FOREST")
print("-" * 70)

model = IsolationForest(
    n_estimators=200,
    max_samples=512,
    contamination=0.01,
    max_features=1.0,
    n_jobs=-1,
    random_state=RANDOM_STATE
)

start_time = time.time()

model.fit(X_train)

training_time = time.time() - start_time

print("Isolation Forest training completed!")
print(f"Training time: {training_time:.2f} seconds")


# ==========================================================
# STEP 4 - SAVE TRAINED MODEL
# ==========================================================

print("\nSTEP 4: SAVING MODEL")
print("-" * 70)

joblib.dump(model, MODEL_PATH)

print("Model saved:", MODEL_PATH)


# ==========================================================
# STEP 5 - EVALUATE ON UNSEEN TEST DATA
# ==========================================================

print("\nSTEP 5: TESTING ANOMALY DETECTION")
print("-" * 70)

test_columns = pd.read_csv(
    TEST_PATH,
    nrows=0
).columns.tolist()

missing_features = [
    column
    for column in feature_columns
    if column not in test_columns
]

if missing_features:
    raise ValueError(
        f"Test dataset is missing features: {missing_features}"
    )

# Binary confusion matrix:
# Actual BENIGN + Predicted NORMAL = TN
# Actual BENIGN + Predicted ANOMALY = FP
# Actual ATTACK + Predicted NORMAL = FN
# Actual ATTACK + Predicted ANOMALY = TP

tn = 0
fp = 0
fn = 0
tp = 0

per_class = {}

test_total = 0
test_chunk_number = 0

for chunk in pd.read_csv(
    TEST_PATH,
    chunksize=CHUNK_SIZE
):

    test_chunk_number += 1

    labels = chunk["Label"].astype(str).str.strip()

    X_test = (
        chunk[feature_columns]
        .astype(np.float32)
    )

    predictions = model.predict(X_test)

    # Isolation Forest:
    #  1 = Normal
    # -1 = Anomaly

    predicted_anomaly = predictions == -1

    actual_attack = (
        labels.to_numpy() != "BENIGN"
    )

    tn += int(np.sum(
        ~actual_attack & ~predicted_anomaly
    ))

    fp += int(np.sum(
        ~actual_attack & predicted_anomaly
    ))

    fn += int(np.sum(
        actual_attack & ~predicted_anomaly
    ))

    tp += int(np.sum(
        actual_attack & predicted_anomaly
    ))

    test_total += len(chunk)

    # Calculate detection rate separately for every class.

    for label in labels.unique():

        mask = (
            labels.to_numpy() == label
        )

        if label not in per_class:
            per_class[label] = {
                "total": 0,
                "detected": 0
            }

        per_class[label]["total"] += int(
            np.sum(mask)
        )

        per_class[label]["detected"] += int(
            np.sum(predicted_anomaly & mask)
        )

    print(
        f"Evaluated test chunk {test_chunk_number} | "
        f"Records processed: {test_total:,}"
    )


# ==========================================================
# STEP 6 - CALCULATE EVALUATION METRICS
# ==========================================================

print("\nSTEP 6: CALCULATING PERFORMANCE")
print("-" * 70)

total = tn + fp + fn + tp

accuracy = (
    (tn + tp) / total
    if total else 0
)

precision = (
    tp / (tp + fp)
    if (tp + fp) else 0
)

attack_recall = (
    tp / (tp + fn)
    if (tp + fn) else 0
)

f1_score = (
    2 * precision * attack_recall
    / (precision + attack_recall)
    if (precision + attack_recall) else 0
)

benign_fpr = (
    fp / (fp + tn)
    if (fp + tn) else 0
)

print(f"Total test records: {total:,}")
print(f"True Negatives: {tn:,}")
print(f"False Positives: {fp:,}")
print(f"False Negatives: {fn:,}")
print(f"True Positives: {tp:,}")

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Attack Precision: {precision:.4f}")
print(f"Attack Recall: {attack_recall:.4f}")
print(f"Attack F1 Score: {f1_score:.4f}")
print(f"BENIGN False Positive Rate: {benign_fpr:.4%}")


# ==========================================================
# STEP 7 - PER-CLASS ANOMALY DETECTION
# ==========================================================

print("\nSTEP 7: PER-CLASS DETECTION RATE")
print("-" * 70)

per_class_report = {}

for label, values in sorted(per_class.items()):

    class_total = values["total"]
    detected = values["detected"]

    detection_rate = (
        detected / class_total
        if class_total else 0
    )

    per_class_report[label] = {
        "test_records": class_total,
        "detected_as_anomaly": detected,
        "detection_rate": round(detection_rate, 6)
    }

    print(
        f"{label:<35} "
        f"Detection rate: {detection_rate:.4f} | "
        f"Detected: {detected:,}/{class_total:,}"
    )


# ==========================================================
# STEP 8 - SAVE CONFUSION MATRIX
# ==========================================================

confusion_matrix = pd.DataFrame(
    [
        [tn, fp],
        [fn, tp]
    ],
    index=["Actual BENIGN", "Actual ATTACK"],
    columns=["Predicted NORMAL", "Predicted ANOMALY"]
)

confusion_matrix.to_csv(MATRIX_PATH)

print("\nConfusion matrix saved:", MATRIX_PATH)


# ==========================================================
# STEP 9 - SAVE EVALUATION REPORT
# ==========================================================

report = {
    "model": "Isolation Forest",
    "training_method": "BENIGN-only unsupervised training",
    "training_benign_records_available": total_benign_rows,
    "training_sample_size": len(X_train),
    "number_of_features": len(feature_columns),
    "n_estimators": 200,
    "max_samples": 512,
    "contamination": 0.01,
    "training_time_seconds": round(training_time, 2),
    "test_records": total,
    "confusion_matrix": {
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    },
    "metrics": {
        "accuracy": round(accuracy, 6),
        "attack_precision": round(precision, 6),
        "attack_recall": round(attack_recall, 6),
        "attack_f1_score": round(f1_score, 6),
        "benign_false_positive_rate": round(benign_fpr, 6)
    },
    "per_class_detection": per_class_report
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(
        report,
        file,
        indent=4
    )

print("Evaluation report saved:", REPORT_PATH)


# ==========================================================
# COMPLETION
# ==========================================================

print("\n" + "=" * 70)
print("ISOLATION FOREST ANOMALY DETECTION COMPLETED!")
print("=" * 70)
