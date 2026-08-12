"""Fraud prediction utilities for FraudGuard."""

import json
from pathlib import Path
import pandas as pd
import joblib
from sqlalchemy import values
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_final.json"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "threshold.json"


FEATURE_NAMES = [
    "Time",
    "V1", "V2", "V3", "V4", "V5",
    "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15",
    "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25",
    "V26", "V27", "V28",
    "Amount",
]


def load_artifacts():
    """Load the trained model, scaler, and threshold."""

    model = XGBClassifier()
    model.load_model(MODEL_PATH)

    scaler = joblib.load(SCALER_PATH)

    with open(THRESHOLD_PATH, "r") as f:
        threshold_config = json.load(f)

    return model, scaler, threshold_config


def predict_transaction(transaction):
    """
    Predict whether a transaction is fraudulent.

    Parameters
    ----------
    transaction:
        Dictionary containing the 30 transaction features.

    Returns
    -------
    dict
        Fraud probability, prediction, and threshold.
    """

    model, scaler, config = load_artifacts()

    threshold = config["threshold"]

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in transaction
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    values = pd.DataFrame(
    [[transaction[feature] for feature in FEATURE_NAMES]],
    columns=FEATURE_NAMES,
)

    scaled_values = scaler.transform(values)

    probability = float(
        model.predict_proba(scaled_values)[0, 1]
    )

    prediction = (
        "FRAUD"
        if probability >= threshold
        else "LEGITIMATE"
    )

    return {
        "fraud_probability": probability,
        "prediction": prediction,
        "threshold": threshold,
    }