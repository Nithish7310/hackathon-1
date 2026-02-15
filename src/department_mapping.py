"""Map risk level and symptoms to recommended medical department using multi-factor scoring."""

from .config import DEPARTMENTS, SYMPTOM_DEPARTMENT_HINTS, FEATURE_DISPLAY_NAMES


# Symptom severity weights for scoring
SYMPTOM_SEVERITY = {
    # Critical (weight 3)
    'chest_pain': 3,
    'shortness_of_breath': 3,
    'confusion': 3,
    'seizures': 3,
    'loss_of_consciousness': 3,
    'bleeding': 3,
    'bloody_cough': 3,
    'difficulty_breathing_lying_down': 3,
    # Moderate (weight 2)
    'fever': 2,
    'palpitations': 2,
    'irregular_heartbeat': 2,
    'wheezing': 2,
    'rapid_breathing': 2,
    'severe_headache': 2,
    'abdominal_pain': 2,
    'vomiting': 2,
    'blood_in_stool': 2,
    'yellow_skin': 2,
    # Minor (weight 1) - all others default to 1
}


def _symptom_display_name(key):
    """Human-readable name for a symptom/history key."""
    return FEATURE_DISPLAY_NAMES.get(key, key.replace("_", " ").title())


def _calculate_department_scores(symptoms_present, medical_history_keys, risk_level):
    """
    Calculate scores for each department based on symptoms, history, and risk.
    Returns dict of {department: (score, contributing_factors)}
    """
    department_scores = {}
    
    # Combine symptoms and history for analysis
    all_factors = symptoms_present + medical_history_keys
    
    for factor in all_factors:
        if factor in SYMPTOM_DEPARTMENT_HINTS:
            dept = SYMPTOM_DEPARTMENT_HINTS[factor]
            severity = SYMPTOM_SEVERITY.get(factor, 1)
            
            if dept not in department_scores:
                department_scores[dept] = {'score': 0.0, 'factors': []}
            
            # Use float for score to avoid confusion with factor list/int
            current_score = float(department_scores[dept]['score'])
            department_scores[dept]['score'] = current_score + float(severity)
            
            # Cast to list to satisfy linter
            factors_list = list(department_scores[dept]['factors'])
            factors_list.append((_symptom_display_name(factor), severity))
            department_scores[dept]['factors'] = factors_list
    
    # Risk level multiplier
    risk_multipliers = {'Low': 1.0, 'Medium': 1.2, 'High': 1.5}
    multiplier = risk_multipliers.get(risk_level, 1.0)
    
    for dept in department_scores:
        department_scores[dept]['score'] *= multiplier
    
    return department_scores


def recommend_department(risk_level, symptoms_present, medical_history_keys):
    """
    Recommend medical department using multi-factor scoring.
    Returns (department_name, reason_string)
    """
    # Critical symptoms that always route to Emergency
    critical_symptoms = {'chest_pain', 'shortness_of_breath', 'confusion', 'seizures',
                        'loss_of_consciousness', 'bleeding', 'bloody_cough'}
    
    # Check for emergency conditions
    if risk_level == "High" and any(s in symptoms_present for s in critical_symptoms):
        critical_found = [_symptom_display_name(s) for s in critical_symptoms if s in symptoms_present]
        reason = f"🚨 High risk with critical symptoms: {', '.join(critical_found[:3])} → Emergency Department"
        return "Emergency", reason
    
    # Calculate department scores
    dept_scores = _calculate_department_scores(symptoms_present, medical_history_keys, risk_level)
    
    if not dept_scores:
        # No specific department indicators
        if risk_level == "High":
            return "Emergency", "High risk with no specialty-specific symptoms → Emergency for comprehensive assessment"
        return "General Medicine", "No specialty-specific symptoms → General Medicine for initial evaluation"
    
    # Sort departments by score
    sorted_depts = sorted(dept_scores.items(), key=lambda x: x[1]['score'], reverse=True)
    top_dept, top_data = sorted_depts[0]
    
    # Build reason string
    top_factors = sorted(top_data['factors'], key=lambda x: x[1], reverse=True)[:4]
    factor_names = [f[0] for f in top_factors]
    
    # Check for multi-system involvement (multiple departments with high scores)
    if len(sorted_depts) >= 2:
        second_dept, second_data = sorted_depts[1]
        if second_data['score'] >= top_data['score'] * 0.7:  # Within 70% of top score
            # Multi-system case
            if risk_level == "High":
                reason = f"⚠️ Multi-system involvement ({top_dept} + {second_dept}). High risk → Emergency for coordinated care"
                return "Emergency", reason
    
    # Specialization rules
    if top_dept == "Cardiology":
        cardiac_count = sum(1 for s in symptoms_present if s in ['chest_pain', 'palpitations', 'irregular_heartbeat', 'leg_swelling'])
        cardiac_history = any(h in medical_history_keys for h in ['heart_disease', 'hypertension'])
        
        if cardiac_count >= 2 or (cardiac_count >= 1 and cardiac_history):
            reason = f"🫀 Cardiac presentation: {', '.join(factor_names)} "
            if cardiac_history:
                reason += f"with history of {', '.join([_symptom_display_name(h) for h in medical_history_keys if h in ['heart_disease', 'hypertension']])} "
            reason += f"→ {top_dept}"
            return top_dept, reason
    
    if top_dept == "Pulmonology":
        resp_count = sum(1 for s in symptoms_present if s in ['cough', 'wheezing', 'shortness_of_breath', 'rapid_breathing'])
        resp_history = any(h in medical_history_keys for h in ['copd', 'asthma'])
        
        if resp_count >= 2 or (resp_count >= 1 and resp_history):
            reason = f"🫁 Respiratory presentation: {', '.join(factor_names)} "
            if resp_history:
                reason += f"with history of {', '.join([_symptom_display_name(h) for h in medical_history_keys if h in ['copd', 'asthma']])} "
            reason += f"→ {top_dept}"
            return top_dept, reason
    
    if top_dept == "Neurology":
        neuro_count = sum(1 for s in symptoms_present if s in ['headache', 'dizziness', 'confusion', 'seizures', 'numbness_tingling'])
        if neuro_count >= 2 or 'seizures' in symptoms_present or 'loss_of_consciousness' in symptoms_present:
            reason = f"🧠 Neurological presentation: {', '.join(factor_names)} → {top_dept}"
            return top_dept, reason
    
    # Default recommendation
    risk_indicator = {"High": "⚠️", "Medium": "ℹ️", "Low": "✓"}[risk_level]
    reason = f"{risk_indicator} {risk_level} risk. Primary concerns: {', '.join(factor_names)} → {top_dept}"
    return top_dept, reason


def recommend_department_from_symptoms_only(symptoms_present, medical_history_keys):
    """
    Recommend department using only symptoms and medical history (no risk level).
    Returns (department_name, reason_string).
    """
    # Assume Medium risk for scoring purposes
    return recommend_department("Medium", symptoms_present, medical_history_keys)
