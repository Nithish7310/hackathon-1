"""ML model training and prediction for risk level classification."""

import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
import xgboost as xgb

from .config import DATA_PATH, MODEL_PATH, MODEL_DIR, ENCODER_PATH
from .preprocessing import load_data, preprocess_train, get_feature_columns


def train_model(use_xgboost=True):
    """
    Load data, preprocess, train classifier, save model and preprocessor.
    Returns (model, preprocessor, metrics_dict).
    """
    from .preprocessing import save_preprocessor

    df = load_data()
    X, y, preprocessor = preprocess_train(df)
    save_preprocessor(preprocessor)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if use_xgboost:
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="mlogloss",
        )
    else:
        model = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)

    model.fit(X_train, y_train)
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    metrics = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model, preprocessor, metrics


def load_model():
    """Load saved model and preprocessor."""
    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        raise FileNotFoundError("Model or preprocessor not found. Train the model first.")
    preprocessor = joblib.load(ENCODER_PATH)
    model = joblib.load(MODEL_PATH)
    return model, preprocessor


def predict_risk(model, preprocessor, patient_dict):
    """
    Predict risk level for a single patient (dict of features).
    Returns (risk_label, probability_dict).
    """
    from .preprocessing import preprocess_inference

    X = preprocess_inference(patient_dict, preprocessor)
    pred_encoded = model.predict(X)[0]
    probs = model.predict_proba(X)[0]
    label_encoder = preprocessor["label_encoder"]
    risk_label = label_encoder.inverse_transform([pred_encoded])[0]
    classes = label_encoder.classes_
    prob_dict = {c: float(p) for c, p in zip(classes, probs)}
    return risk_label, prob_dict


def get_feature_importance(model, feature_names):
    """Get feature importance from tree-based model (Gini/importance_)."""
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        imp = model.get_booster().get_score(importance_type="gain")
        imp = np.array([imp.get(f"f{i}", 0.0) for i in range(len(feature_names))])
    order = np.argsort(imp)[::-1]
    return [(feature_names[i], float(imp[i])) for i in order]
