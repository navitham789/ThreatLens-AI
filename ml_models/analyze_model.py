
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path("ml_models/saved_models/random_forest_model.pkl")
MATRIX_PATH = Path("documentation/random_forest_confusion_matrix.csv")
REPORT_PATH = Path("documentation/random_forest_classification_report.json")

OUTPUT_DIR = Path("documentation")

print("=" * 65)
print("THREATLENS AI - MODEL ERROR ANALYSIS")
print("=" * 65)

# 1. Load confusion matrix
matrix_df = pd.read_csv(MATRIX_PATH, index_col=0)

labels = matrix_df.index.tolist()
matrix = matrix_df.to_numpy()

if matrix.shape[0] != matrix.shape[1]:
    raise ValueError("Confusion matrix is not square.")

if matrix_df.columns.tolist() != labels:
    raise ValueError("Confusion matrix row and column labels differ.")

# 2. Calculate BENIGN false positive rate
benign_index = labels.index("BENIGN")

benign_total = matrix[benign_index].sum()
benign_correct = matrix[benign_index, benign_index]
false_positives = benign_total - benign_correct

benign_fpr = (
    false_positives / benign_total
    if benign_total else 0
)

print("\nBENIGN TRAFFIC ANALYSIS")
print("-" * 65)

print(f"Actual BENIGN records: {benign_total:,}")
print(f"Correctly identified: {benign_correct:,}")
print(f"Incorrectly flagged as attacks: {false_positives:,}")
print(f"BENIGN false positive rate: {benign_fpr:.6%}")

# 3. Show attack-class recall
print("\nATTACK CLASS RECALL")
print("-" * 65)

for i, label in enumerate(labels):
    support = matrix[i].sum()
    correct = matrix[i, i]

    recall = correct / support if support else 0

    print(
        f"{label:<35} "
        f"Recall: {recall:.4f} | "
        f"Test records: {support:,}"
    )

# 4. Find the most common classification errors
print("\nTOP CLASSIFICATION ERRORS")
print("-" * 65)

errors = []

for i, actual_label in enumerate(labels):
    for j, predicted_label in enumerate(labels):
        if i != j and matrix[i, j] > 0:
            errors.append({
                "Actual": actual_label,
                "Predicted": predicted_label,
                "Count": int(matrix[i, j])
            })

errors.sort(key=lambda item: item["Count"], reverse=True)

if errors:
    for item in errors[:15]:
        print(
            f"Actual: {item['Actual']} | "
            f"Predicted: {item['Predicted']} | "
            f"Count: {item['Count']:,}"
        )
else:
    print("No classification errors found.")

pd.DataFrame(errors).to_csv(
    OUTPUT_DIR / "random_forest_error_analysis.csv",
    index=False
)

# 5. Analyze feature importance
print("\nLoading trained model for feature analysis...")

model = joblib.load(MODEL_PATH)

feature_importance = pd.DataFrame({
    "Feature": model.feature_names_in_,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nTOP 20 IMPORTANT FEATURES")
print("-" * 65)

print(
    feature_importance.head(20).to_string(index=False)
)

feature_importance.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv",
    index=False
)

print("\nReports saved:")
print("documentation/random_forest_error_analysis.csv")
print("documentation/random_forest_feature_importance.csv")

print("\nMODEL ERROR ANALYSIS COMPLETED!")
