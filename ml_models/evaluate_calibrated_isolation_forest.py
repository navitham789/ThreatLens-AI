
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# ==========================================================
# THREATLENS AI - CALIBRATED ISOLATION FOREST TEST EVALUATION
# ==========================================================

MODEL_PATH = Path("ml_models/saved_models/isolation_forest_model.pkl")
TEST_PATH = Path("dataset/processed/test_dataset.csv")
CALIBRATION_PATH = Path(
    "documentation/isolation_forest_threshold_calibration.json"
)

OUTPUT_DIR = Path("documentation")

REPORT_PATH = (
    OUTPUT_DIR / "isolation_forest_calibrated_test_report.json"
)
CLASS_REPORT_PATH = (
    OUTPUT_DIR / "isolation_forest_calibrated_class_report.csv"
)
CONFUSION_PATH = (
    OUTPUT_DIR / "isolation_forest_calibrated_confusion_matrix.csv"
)

print("=" * 70)
print("THREATLENS AI - CALIBRATED ISOLATION FOREST TEST EVALUATION")
print("=" * 70)

# STEP 1 - Check required files

for path in [MODEL_PATH, TEST_PATH, CALIBRATION_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

# STEP 2 - Load model and calibrated threshold

print("\nSTEP 1: Loading model and calibration report...")

model = joblib.load(MODEL_PATH)

with open(CALIBRATION_PATH, "r", encoding="utf-8") as file:
    calibration = json.load(file)

threshold = float(
    calibration["selected_decision_function_threshold"]
)

print("Model loaded successfully.")
print(f"Calibrated decision threshold: {threshold:.8f}")

# STEP 3 - Load original test dataset

print("\nSTEP 2: Loading untouched test dataset...")

df = pd.read_csv(TEST_PATH)

if "Label" not in df.columns:
    raise ValueError("Label column is missing.")

if df["Label"].isna().any():
    raise ValueError("Missing labels found.")

X = df.drop(columns=["Label"])
original_labels = df["Label"].astype(str)

if X.shape[1] != model.n_features_in_:
    raise ValueError(
        f"Feature mismatch: test has {X.shape[1]} features, "
        f"model expects {model.n_features_in_}."
    )

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("NaN or infinite feature values found.")

y_true = (original_labels != "BENIGN").astype(int).to_numpy()

print(f"Test records: {len(df):,}")
print(f"Features: {X.shape[1]}")
print(f"BENIGN records: {(y_true == 0).sum():,}")
print(f"Attack records: {(y_true == 1).sum():,}")

# STEP 4 - Calculate anomaly scores

print("\nSTEP 3: Calculating test anomaly scores...")

decision_scores = model.decision_function(X)

print("Anomaly scores calculated.")

# STEP 5 - Generate predictions using both thresholds

print("\nSTEP 4: Generating predictions...")

default_predictions = (decision_scores < 0).astype(int)

calibrated_predictions = (
    decision_scores < threshold
).astype(int)

# STEP 6 - Calculate binary classification metrics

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


default_metrics = calculate_metrics(
    y_true,
    default_predictions
)

calibrated_metrics = calculate_metrics(
    y_true,
    calibrated_predictions
)

# STEP 7 - Per-attack-class detection analysis

print("\nSTEP 5: Calculating per-class detection rates...")

class_rows = []

for label in sorted(original_labels.unique()):
    mask = (original_labels == label).to_numpy()

    support = int(mask.sum())
    detected = int(calibrated_predictions[mask].sum())

    class_rows.append({
        "class": label,
        "support": support,
        "detected_as_anomaly": detected,
        "missed": support - detected,
        "detection_rate": float(detected / support),
        "mean_anomaly_score": float(
            (-decision_scores[mask]).mean()
        ),
    })

class_df = pd.DataFrame(class_rows)

class_df.to_csv(CLASS_REPORT_PATH, index=False)

# STEP 8 - Save confusion matrix

cm = confusion_matrix(
    y_true,
    calibrated_predictions,
    labels=[0, 1]
)

confusion_df = pd.DataFrame(
    cm,
    index=["Actual BENIGN", "Actual ATTACK"],
    columns=["Predicted BENIGN", "Predicted ATTACK"]
)

confusion_df.to_csv(CONFUSION_PATH)

# STEP 9 - Save complete report

report = {
    "model": "IsolationForest",
    "evaluation_dataset": "Original untouched test dataset",
    "test_records": int(len(df)),
    "feature_count": int(X.shape[1]),
    "selected_decision_function_threshold": threshold,
    "default_threshold_metrics": default_metrics,
    "calibrated_threshold_metrics": calibrated_metrics,
    "per_class_detection": class_rows,
    "classification_report": classification_report(
        y_true,
        calibrated_predictions,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        output_dict=True,
        zero_division=0,
    ),
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# STEP 10 - Display results

print("\n" + "=" * 70)
print("ORIGINAL TEST DATASET - EVALUATION RESULTS")
print("=" * 70)

print("\nDEFAULT THRESHOLD")
for key, value in default_metrics.items():
    print(f"{key}: {value}")

print("\nCALIBRATED THRESHOLD")
print(f"Threshold: {threshold:.8f}")

for key, value in calibrated_metrics.items():
    print(f"{key}: {value}")

print("\nPER-CLASS DETECTION RESULTS")
print(class_df.to_string(index=False))

print("\nSaved files:")
print(REPORT_PATH)
print(CLASS_REPORT_PATH)
print(CONFUSION_PATH)

print("\nCALIBRATED ISOLATION FOREST TEST EVALUATION COMPLETED!")
