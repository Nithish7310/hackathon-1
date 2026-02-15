"""Data preprocessing for the triage dataset."""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder

from .config import DATA_PATH, MODEL_DIR, ENCODER_PATH, RISK_LEVELS


def load_data(path=None):
    """Load patient dataset from CSV."""
    path = path or DATA_PATH
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run data/generate_data.py first."
        )
    return pd.read_csv(path)


def get_feature_columns(df):
    """Return list of feature column names (exclude target)."""
    return [c for c in df.columns if c != "risk_level"]


def preprocess_train(df):
    """
    Preprocess training data: encode target, scale numerical features.
    Returns (X, y, preprocessor_dict).
    """
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].copy()
    y = df["risk_level"].copy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Only scale continuous vital signs, leave binary flags (0/1) as is
    continuous_cols = ["age", "heart_rate", "systolic_bp", "diastolic_bp", "temperature", "spo2"]
    numeric_cols = [c for c in continuous_cols if c in X.columns]
    
    scaler = StandardScaler()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    preprocessor = {
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_columns": feature_cols,
        "numeric_columns": numeric_cols,
    }
    return X, y_encoded, preprocessor


def preprocess_inference(df_or_dict, preprocessor):
    """
    Preprocess a single row or DataFrame for prediction.
    preprocessor: dict with 'scaler', 'feature_columns', 'numeric_columns'.
    """
    if isinstance(df_or_dict, dict):
        df = pd.DataFrame([df_or_dict])
    else:
        df = df_or_dict.copy()
    feature_cols = preprocessor["feature_columns"]
    numeric_cols = preprocessor["numeric_columns"]
    scaler = preprocessor["scaler"]
    # Ensure columns exist and order
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0
    df = df[feature_cols]
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    return df


def save_preprocessor(preprocessor):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, ENCODER_PATH)


def load_preprocessor():
    if not ENCODER_PATH.exists():
        return None
    return joblib.load(ENCODER_PATH)
