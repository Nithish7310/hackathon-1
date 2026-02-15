"""SHAP-based explainability for triage predictions."""

import numpy as np
import shap
from .config import FEATURE_DISPLAY_NAMES


def get_shap_explainer(model, X_background, feature_names):
    """
    Create SHAP explainer (TreeExplainer for RF/XGBoost).
    X_background: small sample for background (e.g. 100 rows).
    """
    if len(X_background) > 100:
        X_background = X_background.iloc[:100]
    explainer = shap.TreeExplainer(model, X_background, feature_perturbation="interventional")
    return explainer


def explain_prediction(explainer, X_single, feature_names, class_index=0, top_k=12):
    """
    Get SHAP values for a single prediction.
    For multi-class, class_index is the predicted class (0=Low, 1=Medium, 2=High typically).
    Returns list of (feature_name, display_name, shap_value) sorted by |shap_value|.
    """
    shap_values = explainer.shap_values(X_single)
    if isinstance(shap_values, list):
        idx = min(class_index, len(shap_values) - 1)
        shap_values = shap_values[idx]
    sv = shap_values[0] if hasattr(shap_values, '__getitem__') and len(shap_values) else shap_values
    if hasattr(sv, 'shape') and len(sv.shape) > 1:
        sv = sv[0]
    display_names = [FEATURE_DISPLAY_NAMES.get(f, f) for f in feature_names]
    combined = list(zip(feature_names, display_names, sv))
    combined.sort(key=lambda x: abs(x[2]), reverse=True)
    return [(f, d, float(v)) for f, d, v in combined[:top_k]]


def get_waterfall_data(explainer, X_single, feature_names, class_index=0):
    """Return SHAP values for waterfall plot (one class). Used for visualization."""
    shap_values = explainer.shap_values(X_single)
    if isinstance(shap_values, list):
        shap_values = shap_values[class_index] if class_index < len(shap_values) else shap_values[0]
    sv = shap_values[0]
    return {
        "features": [FEATURE_DISPLAY_NAMES.get(f, f) for f in feature_names],
        "values": [float(v) for v in sv],
    }

def get_patient_explanation(model, patient_dict, prediction, probabilities, preprocessor=None, top_k=5):
    """
    Generate patient-friendly explanation of triage prediction with contextual insights.
    Returns: {
        'confidence': float,
        'contributing_factors': [(feature_display_name, feature_value, impact_description, impact_percent)]
    }
    """
    import pandas as pd
    from .preprocessing import preprocess_inference
    
    # Get confidence score (probability of predicted class)
    confidence = probabilities.get(prediction, 0) * 100
    
    # Prepare data for SHAP - must match model's expected input (preprocessed)
    if preprocessor:
        X_df = preprocess_inference(patient_dict, preprocessor)
    else:
        X_df = pd.DataFrame([patient_dict])
    
    # Vital sign thresholds for contextual explanations
    VITAL_THRESHOLDS = {
        'heart_rate': {'low': 60, 'high': 100, 'critical_low': 50, 'critical_high': 120},
        'systolic_bp': {'normal': 120, 'elevated': 130, 'high': 140, 'critical': 160},
        'diastolic_bp': {'normal': 80, 'high': 90, 'critical': 100},
        'temperature': {'low': 36.0, 'normal': 37.0, 'fever': 38.0, 'high_fever': 39.5},
        'spo2': {'critical': 90, 'low': 95, 'normal': 98}
    }
    
    # Symptom interaction patterns
    SYMPTOM_INTERACTIONS = {
        ('chest_pain', 'shortness_of_breath'): "Chest pain combined with shortness of breath suggests potential cardiac emergency",
        ('chest_pain', 'palpitations'): "Chest pain with palpitations indicates cardiac concern requiring immediate attention",
        ('fever', 'cough', 'shortness_of_breath'): "Fever, cough, and breathing difficulty suggest respiratory infection",
        ('headache', 'confusion', 'fever'): "Headache with confusion and fever may indicate serious infection",
        ('abdominal_pain', 'vomiting', 'fever'): "Abdominal pain with vomiting and fever suggests acute abdominal condition",
    }
    
    def get_contextual_description(feat_name, feat_value, shap_val):
        """Generate contextual description for a feature's impact."""
        direction = "increased" if shap_val > 0 else "decreased"
        
        # Vital signs with thresholds
        if feat_name == 'heart_rate' and isinstance(feat_value, (int, float)):
            thresholds = VITAL_THRESHOLDS['heart_rate']
            if feat_value < thresholds['critical_low']:
                return f"Critically low heart rate ({feat_value} bpm, normal: 60-100) significantly {direction} risk"
            elif feat_value < thresholds['low']:
                return f"Low heart rate ({feat_value} bpm) {direction} risk"
            elif feat_value > thresholds['critical_high']:
                return f"Critically high heart rate ({feat_value} bpm) significantly {direction} risk"
            elif feat_value > thresholds['high']:
                return f"Elevated heart rate ({feat_value} bpm, normal: 60-100) {direction} risk"
        
        if feat_name == 'systolic_bp' and isinstance(feat_value, (int, float)):
            thresholds = VITAL_THRESHOLDS['systolic_bp']
            if feat_value > thresholds['critical']:
                return f"Critically high systolic BP ({feat_value} mmHg, normal: <140) significantly {direction} risk"
            elif feat_value > thresholds['high']:
                return f"High systolic BP ({feat_value} mmHg) {direction} risk"
            elif feat_value > thresholds['elevated']:
                return f"Elevated systolic BP ({feat_value} mmHg) {direction} risk"
        
        if feat_name == 'spo2' and isinstance(feat_value, (int, float)):
            thresholds = VITAL_THRESHOLDS['spo2']
            if feat_value < thresholds['critical']:
                return f"Critically low oxygen saturation ({feat_value}%, normal: >95%) significantly {direction} risk"
            elif feat_value < thresholds['low']:
                return f"Low oxygen saturation ({feat_value}%, normal: >95%) {direction} risk"
        
        if feat_name == 'temperature' and isinstance(feat_value, (int, float)):
            thresholds = VITAL_THRESHOLDS['temperature']
            if feat_value > thresholds['high_fever']:
                return f"High fever ({feat_value}°C) significantly {direction} risk"
            elif feat_value > thresholds['fever']:
                return f"Fever ({feat_value}°C, normal: ~37°C) {direction} risk"
            elif feat_value < thresholds['low']:
                return f"Low body temperature ({feat_value}°C) {direction} risk"
        
        # Medical history
        if feat_name in ['diabetes', 'hypertension', 'heart_disease', 'copd', 'cancer', 'stroke', 'kidney_disease']:
            if feat_value == 1:
                return f"History of {FEATURE_DISPLAY_NAMES.get(feat_name, feat_name)} {direction} risk due to comorbidity"
        
        # Symptoms (binary)
        if feat_value == 1:
            return f"{FEATURE_DISPLAY_NAMES.get(feat_name, feat_name)} (present) {direction} risk"
        elif feat_value == 0:
            return f"Absence of {FEATURE_DISPLAY_NAMES.get(feat_name, feat_name)} {direction} risk"
        
        # Default
        return f"{FEATURE_DISPLAY_NAMES.get(feat_name, feat_name)} ({feat_value}) {direction} risk"
    
    # Get SHAP explainer and values
    try:
        # For XGBoost, TreeExplainer works best with the model object directly 
        # but needs correctly formatted input data.
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_df)
        
        # Handle multi-class output - find the index of the predicted class
        # LabelEncoder sorts classes alphabetically: ['High', 'Low', 'Medium']
        if preprocessor and 'label_encoder' in preprocessor:
            risk_levels = list(preprocessor['label_encoder'].classes_)
        else:
            risk_levels = ['High', 'Low', 'Medium']
            
        try:
            predicted_class_idx = risk_levels.index(prediction)
        except ValueError:
            # Fallback if prediction string doesn't match
            predicted_class_idx = 0
        
        if isinstance(shap_values, list):
            sv = shap_values[predicted_class_idx][0]
        else:
            sv = shap_values[0]
            
        # Ensure sv is 1D (some versions return (1, num_features))
        if hasattr(sv, 'shape') and len(sv.shape) > 1:
            sv = sv.flatten()
        
        # Get feature names from DataFrame
        feature_names = list(X_df.columns)
        
        # Get top contributing features
        feature_impacts = []
        for i, (feat_name, shap_val) in enumerate(zip(feature_names, sv)):
            if abs(shap_val) > 0.001:  # Only include meaningful contributions
                # Get display name
                display_name = FEATURE_DISPLAY_NAMES.get(feat_name, feat_name.replace('_', ' ').title())
                
                # Get feature value from original dict
                feat_value = patient_dict.get(feat_name, 'N/A')
                
                # Create contextual impact description
                impact_desc = get_contextual_description(feat_name, feat_value, shap_val)
                
                # Calculate impact percentage (relative to sum of absolute SHAP values)
                impact_percent = abs(shap_val) / (np.sum(np.abs(sv)) + 1e-10) * 100
                
                feature_impacts.append((display_name, feat_value, impact_desc, impact_percent, abs(shap_val)))
        
        # Sort by absolute SHAP value and take top_k
        feature_impacts.sort(key=lambda x: x[4], reverse=True)
        contributing_factors = [(name, val, desc, pct) for name, val, desc, pct, _ in feature_impacts[:top_k]]
        
        # Detect symptom interactions
        present_symptoms = [k for k, v in patient_dict.items() if v == 1 and k in ['chest_pain', 'shortness_of_breath', 'palpitations', 'fever', 'cough', 'headache', 'confusion', 'abdominal_pain', 'vomiting']]
        
        for interaction_symptoms, interaction_desc in SYMPTOM_INTERACTIONS.items():
            if all(s in present_symptoms for s in interaction_symptoms):
                # Add interaction as a contributing factor
                contributing_factors.insert(0, (
                    "Symptom Interaction",
                    " + ".join([FEATURE_DISPLAY_NAMES.get(s, s) for s in interaction_symptoms]),
                    interaction_desc,
                    0  # Don't assign percentage to interactions
                ))
                break  # Only show one interaction
        
    except Exception as e:
        # Fallback if SHAP fails
        contributing_factors = [(
            "Analysis",
            "N/A",
            f"Unable to generate detailed explanation. Prediction based on overall patient profile.",
            0
        )]
    
    return {
        'confidence': confidence,
        'contributing_factors': contributing_factors
    }
