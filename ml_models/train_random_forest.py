
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# --------------------------------------------------
# THREATLENS AI - RANDOM FOREST CLASSIFIER
# --------------------------------------------------

TRAIN_PATH = Path("dataset/processed/train_dataset.csv")
TEST_PATH = Path("dataset/processed/test_dataset.csv")

MODEL_DIR = Path("ml_models/saved_models")
REPORT_DIR = Path("documentation")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "random_forest_model.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"

RANDOM_STATE = 42

print("=" * 70)
print("THREATLENS AI - RANDOM FOREST TRAINING")
print("=" * 70)

# 1. Load datasets
print("\nLoading training dataset...")
train_df = pd.read_csv(TRAIN_PATH)

print("Loading testing dataset...")
test_df = pd.read_csv(TEST_PATH)

print(f"Training records: {len(train_df):,}")
print(f"Testing records: {len(test_df):,}")

# 2. Separate features and labels
X_train = train_df.drop(columns=["Label"])
y_train = train_df["Label"]

X_test = test_df.drop(columns=["Label"])
y_test = test_df["Label"]

# 3. Verify feature consistency
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing features do not match!")

# 4. Encode labels
encoder = LabelEncoder()

y_train_encoded = encoder.fit_transform(y_train)

unknown_test_labels = set(y_test) - set(encoder.classes_)

if unknown_test_labels:
    raise ValueError(
        f"Test contains labels absent from training: {unknown_test_labels}"
    )

y_test_encoded = encoder.transform(y_test)

print(f"\nNumber of classes: {len(encoder.classes_)}")
print("Classes:", list(encoder.classes_))

# 5. Build Random Forest
print("\nCreating Random Forest classifier...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1
)

# 6. Train
print("\nTraining started...")
start_time = time.time()

model.fit(X_train, y_train_encoded)

training_time = time.time() - start_time

print(f"\nTraining completed in {training_time / 60:.2f} minutes.")

# 7. Predict
print("\nPredicting test records...")
y_pred = model.predict(X_test)

# 8. Evaluate
accuracy = accuracy_score(y_test_encoded, y_pred)

macro_f1 = f1_score(
    y_test_encoded,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test_encoded,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

print(f"Accuracy:       {accuracy:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1:    {weighted_f1:.4f}")

print("\nCLASSIFICATION REPORT")
print("-" * 70)

report = classification_report(
    y_test_encoded,
    y_pred,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
)

print(report)

# 9. Save confusion matrix
matrix = confusion_matrix(
    y_test_encoded,
    y_pred,
    labels=np.arange(len(encoder.classes_))
)

matrix_df = pd.DataFrame(
    matrix,
    index=encoder.classes_,
    columns=encoder.classes_
)

matrix_df.to_csv(
    REPORT_DIR / "random_forest_confusion_matrix.csv"
)

# 10. Save classification report
report_dict = classification_report(
    y_test_encoded,
    y_pred,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    output_dict=True,
    zero_division=0
)

with open(
    REPORT_DIR / "random_forest_classification_report.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(report_dict, file, indent=4)

# 11. Save model and encoder
joblib.dump(model, MODEL_PATH)
joblib.dump(encoder, ENCODER_PATH)

print("\nSaved model:", MODEL_PATH)
print("Saved encoder:", ENCODER_PATH)

print("\n" + "=" * 70)
print("RANDOM FOREST TRAINING COMPLETED!")
print("=" * 70)
