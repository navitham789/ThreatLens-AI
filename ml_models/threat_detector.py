
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

RF_MODEL_PATH = (
    BASE_DIR / "saved_models" / "random_forest_model_compressed.pkl"
)
LABEL_ENCODER_PATH = BASE_DIR / "saved_models" / "label_encoder.pkl"
IF_MODEL_PATH = BASE_DIR / "saved_models" / "isolation_forest_model.pkl"

CALIBRATION_PATH = (
    PROJECT_DIR
    / "documentation"
    / "isolation_forest_threshold_calibration.json"
)


class ThreatDetector:

    def __init__(self):

        print("Loading ThreatLens AI models...")

        for path in [
            RF_MODEL_PATH,
            LABEL_ENCODER_PATH,
            IF_MODEL_PATH,
            CALIBRATION_PATH,
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required file not found: {path}"
                )

        self.rf_model = joblib.load(RF_MODEL_PATH)
        self.label_encoder = joblib.load(LABEL_ENCODER_PATH)
        self.if_model = joblib.load(IF_MODEL_PATH)

        with open(CALIBRATION_PATH, "r", encoding="utf-8") as file:
            calibration = json.load(file)

        self.if_threshold = float(
            calibration["selected_decision_function_threshold"]
        )

        self.feature_columns = list(
            self.rf_model.feature_names_in_
        )

        if self.if_model.n_features_in_ != len(self.feature_columns):
            raise ValueError(
                "Random Forest and Isolation Forest feature counts differ."
            )

        print("Compressed Random Forest loaded.")
        print("Isolation Forest loaded.")
        print(f"Features expected: {len(self.feature_columns)}")
        print(f"Isolation threshold: {self.if_threshold:.8f}")
        print("ThreatLens AI detection engine ready!")

    @property
    def is_ready(self):
        try:
            return (
                self.rf_model is not None
                and self.if_model is not None
                and self.label_encoder is not None
                and len(self.feature_columns) == 70
                and self.if_model.n_features_in_ == 70
            )
        except (AttributeError, TypeError):
            return False

    def predict(self, traffic_data):

        if not isinstance(traffic_data, pd.DataFrame):
            raise TypeError("traffic_data must be a pandas DataFrame.")

        missing_features = [
            col for col in self.feature_columns
            if col not in traffic_data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing features: {missing_features}"
            )

        X = traffic_data[self.feature_columns].copy()

        if not np.isfinite(X.to_numpy()).all():
            raise ValueError(
                "Traffic data contains NaN or infinite values."
            )

        rf_encoded_predictions = self.rf_model.predict(X)

        rf_predictions = self.label_encoder.inverse_transform(
            rf_encoded_predictions.astype(int)
        )

        rf_probabilities = self.rf_model.predict_proba(X)

        encoded_classes = self.rf_model.classes_.astype(int)

        decoded_classes = self.label_encoder.inverse_transform(
            encoded_classes
        )

        attack_columns = [
            index
            for index, label in enumerate(decoded_classes)
            if label != "BENIGN"
        ]

        attack_probabilities = rf_probabilities[
            :, attack_columns
        ].sum(axis=1)

        if_scores = self.if_model.decision_function(X)
        anomaly_scores = -if_scores
        anomaly_flags = if_scores < self.if_threshold

        results = []

        for index in range(len(X)):

            rf_label = str(rf_predictions[index])
            is_anomaly = bool(anomaly_flags[index])

            if rf_label != "BENIGN":
                status = "ATTACK_DETECTED"
                reason = "Random Forest classified known attack."
                attack_type = rf_label

            elif is_anomaly:
                status = "ANOMALY_REVIEW"
                reason = (
                    "Isolation Forest flagged unusual traffic. "
                    "Attack is not confirmed."
                )
                attack_type = "Unclassified anomaly"

            else:
                status = "BENIGN"
                reason = "No threat detected by either model."
                attack_type = "BENIGN"

            results.append({
                "status": status,
                "attack_type": attack_type,
                "random_forest_prediction": rf_label,
                "random_forest_attack_probability": float(
                    attack_probabilities[index]
                ),
                "isolation_forest_anomaly": is_anomaly,
                "isolation_forest_anomaly_score": float(
                    anomaly_scores[index]
                ),
                "reason": reason,
            })

        return pd.DataFrame(results)


if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("THREATLENS AI - MODEL INTEGRATION TEST")
    print("=" * 70)

    detector = ThreatDetector()

    test_path = (
        PROJECT_DIR / "dataset" / "processed" / "test_dataset.csv"
    )

    print("\nLoading 10 sample traffic records...")

    sample = pd.read_csv(test_path, nrows=10)
    traffic = sample.drop(columns=["Label"])

    results = detector.predict(traffic)

    print("\nCOMBINED MODEL PREDICTIONS")
    print(results.to_string(index=False))

    output_path = (
        PROJECT_DIR
        / "documentation"
        / "model_integration_sample.csv"
    )

    results.to_csv(output_path, index=False)

    print("\nSaved integration results:")
    print(output_path)

    print("\nMODEL INTEGRATION TEST COMPLETED!")
