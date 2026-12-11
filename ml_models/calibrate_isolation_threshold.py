
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
)

# ==========================================================
# THREATLENS AI - ISOLATION FOREST THRESHOLD CALIBRATION
# ==========================================================

MODEL_PATH = Path("ml_models/saved_models/isolation_forest_model.pkl")
VALIDATION_PATH = Path(
    "dataset/processed/isolation_validation_dataset.csv"
)

OUTPUT_DIR = Path("documentation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES_PATH = (
    OUTPUT_DIR / "isolation_forest_threshold_candidates.csv"
)
REPORT_PATH = (
    OUTPUT_DIR / "isolation_forest_threshold_calibration.json"
)

MAX_FALSE_POSITIVE_RATE = 0.01

print("=" * 70)
print("THREATLENS AI - ISOLATION FOREST THRESHOLD CALIBRATION")
print("=" * 70)

# STEP 1 - Check files

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not VALIDATION_PATH.exists():
    raise FileNotFoundError(
        f"Validation dataset not found: {VALIDATION_PATH}"
    )

# STEP 2 - Load model

print("\nSTEP 1: Loading Isolation Forest model...")

import joblib

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")

# STEP 3 - Load validation dataset

print("\nSTEP 2: Loading validation dataset...")

df = pd.read_csv(VALIDATION_PATH)

if "Label" not in df.columns:
    raise ValueError("Label column is missing.")

if df["Label"].isna().any():
    raise ValueError("Missing labels found.")

X = df.drop(columns=["Label"])
y = (df["Label"] != "BENIGN").astype(int).to_numpy()

if X.shape[1] != model.n_features_in_:
    raise ValueError(
        f"Feature mismatch: dataset has {X.shape[1]} features, "
        f"model expects {model.n_features_in_}."
    )

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("NaN or infinite feature values found.")

print(f"Validation records: {len(df):,}")
print(f"Features: {X.shape[1]}")
print(f"BENIGN records: {(y == 0).sum():,}")
print(f"Attack records: {(y == 1).sum():,}")

# STEP 4 - Calculate anomaly scores

print("\nSTEP 3: Calculating anomaly scores...")

decision_scores = model.decision_function(X)

# Lower decision_function scores mean more anomalous.
# Negating the scores makes higher values more anomalous.
anomaly_scores = -decision_scores

print("Anomaly scores calculated.")

# STEP 5 - Generate threshold candidates

print("\nSTEP 4: Finding suitable thresholds...")

fpr, tpr, thresholds = roc_curve(
    y,
    anomaly_scores,
    drop_intermediate=False
)

total_attacks = int((y == 1).sum())
total_benign = int((y == 0).sum())

true_positives = tpr * total_attacks
false_positives = fpr * total_benign

precision = np.divide(
    true_positives,
    true_positives + false_positives,
    out=np.zeros_like(true_positives),
    where=(true_positives + false_positives) != 0
)

recall = tpr

f1 = np.divide(
    2 * precision * recall,
    precision + recall,
    out=np.zeros_like(precision),
    where=(precision + recall) != 0
)

eligible = (
    (fpr <= MAX_FALSE_POSITIVE_RATE)
    & np.isfinite(thresholds)
)

if not eligible.any():
    raise RuntimeError(
        "No threshold satisfies the maximum false positive rate."
    )

eligible_indices = np.where(eligible)[0]

best_index = eligible_indices[
    np.argmax(f1[eligible_indices])
]

selected_anomaly_threshold = float(thresholds[best_index])
selected_decision_threshold = -selected_anomaly_threshold

# STEP 6 - Evaluate default and calibrated thresholds

print("\nSTEP 5: Comparing default and calibrated thresholds...")

default_predictions = (decision_scores < 0).astype(int)

calibrated_predictions = (
    anomaly_scores >= selected_anomaly_threshold
).astype(int)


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
        "accuracy": float((tn + tp) / (tn + fp + fn + tp)),
        "precision": float(precision_score(
            actual, predicted, zero_division=0
        )),
        "recall": float(recall_score(
            actual, predicted, zero_division=0
        )),
        "f1_score": float(f1_score(
            actual, predicted, zero_division=0
        )),
        "false_positive_rate": float(fp / (fp + tn)),
    }


default_metrics = calculate_metrics(y, default_predictions)
calibrated_metrics = calculate_metrics(y, calibrated_predictions)

# STEP 7 - Save top eligible threshold candidates

candidate_df = pd.DataFrame({
    "anomaly_score_threshold": thresholds[eligible],
    "decision_function_threshold": -thresholds[eligible],
    "false_positive_rate": fpr[eligible],
    "precision": precision[eligible],
    "recall": recall[eligible],
    "f1_score": f1[eligible],
})

candidate_df = candidate_df.sort_values(
    by=["f1_score", "precision"],
    ascending=False
).head(100)

candidate_df.to_csv(CANDIDATES_PATH, index=False)

# STEP 8 - Save calibration report

report = {
    "model": "IsolationForest",
    "validation_records": int(len(df)),
    "feature_count": int(X.shape[1]),
    "benign_records": total_benign,
    "attack_records": total_attacks,
    "maximum_allowed_false_positive_rate": MAX_FALSE_POSITIVE_RATE,
    "default_threshold": 0.0,
    "selected_anomaly_score_threshold": selected_anomaly_threshold,
    "selected_decision_function_threshold": selected_decision_threshold,
    "default_metrics": default_metrics,
    "calibrated_metrics": calibrated_metrics,
    "threshold_selection": (
        "Maximum F1 among thresholds with validation FPR <= 1%"
    ),
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# STEP 9 - Display results

print("\n" + "=" * 70)
print("THRESHOLD CALIBRATION RESULTS")
print("=" * 70)

print("\nDEFAULT THRESHOLD (decision_function < 0)")
for key, value in default_metrics.items():
    print(f"{key}: {value}")

print("\nCALIBRATED THRESHOLD")
print(f"Anomaly score threshold: {selected_anomaly_threshold:.8f}")
print(
    "Decision function threshold: "
    f"{selected_decision_threshold:.8f}"
)

for key, value in calibrated_metrics.items():
    print(f"{key}: {value}")

print("\nSaved files:")
print(CANDIDATES_PATH)
print(REPORT_PATH)

print("\nISOLATION FOREST THRESHOLD CALIBRATION COMPLETED!")
