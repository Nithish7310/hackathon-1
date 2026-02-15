"""
Generate synthetic patient dataset for smart triage model training.
Creates realistic distributions for symptoms, vitals, and risk levels with:
- Clinically realistic symptom clusters
- Correlation between medical history and symptoms
- Risk-based vital sign patterns
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Allow importing from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SYMPTOM_OPTIONS, HISTORY_OPTIONS

np.random.seed(42)

N_SAMPLES = 10000  # Increased from 5000 for better accuracy

# Symptom clusters (clinically realistic combinations)
SYMPTOM_CLUSTERS = {
    'cardiac': ['chest_pain', 'palpitations', 'chest_tightness', 'irregular_heartbeat', 'leg_swelling', 'shortness_of_breath', 'difficulty_breathing_lying_down'],
    'respiratory': ['cough', 'wheezing', 'shortness_of_breath', 'rapid_breathing', 'chest_tightness'],
    'neurological': ['headache', 'dizziness', 'confusion', 'vision_changes', 'numbness_tingling', 'memory_loss'],
    'gastrointestinal': ['abdominal_pain', 'nausea', 'vomiting', 'diarrhea', 'loss_of_appetite', 'heartburn'],
    'infectious': ['fever', 'chills', 'fatigue', 'muscle_pain', 'night_sweats', 'weakness'],
    'musculoskeletal': ['back_pain', 'joint_pain', 'muscle_pain', 'swelling_limbs'],
}

# Medical history -> symptom correlations
HISTORY_SYMPTOM_CORRELATION = {
    'heart_disease': ['chest_pain', 'palpitations', 'shortness_of_breath', 'leg_swelling', 'fatigue'],
    'diabetes': ['frequent_urination', 'vision_changes', 'fatigue', 'weakness', 'unexplained_weight_loss'],
    'hypertension': ['headache', 'dizziness', 'vision_changes'],
    'copd': ['cough', 'wheezing', 'shortness_of_breath', 'fatigue'],
    'asthma': ['wheezing', 'cough', 'shortness_of_breath', 'chest_tightness'],
    'kidney_disease': ['swelling_limbs', 'fatigue', 'frequent_urination', 'nausea'],
    'cancer': ['fatigue', 'unexplained_weight_loss', 'night_sweats', 'loss_of_appetite'],
    'stroke': ['confusion', 'dizziness', 'headache', 'numbness_tingling', 'vision_changes'],
    'liver_disease': ['yellow_skin', 'abdominal_pain', 'nausea', 'fatigue'],
    'arthritis': ['joint_pain', 'swelling_limbs', 'back_pain'],
}

def assign_risk(row):
    """Enhanced risk scoring based on vitals, symptoms, and history."""
    risk_score = 0
    
    # Abnormal vitals (weighted)
    if row["heart_rate"] > 100 or row["heart_rate"] < 60:
        risk_score += 2
    if row["heart_rate"] > 120 or row["heart_rate"] < 50:
        risk_score += 2  # Severe abnormality
    
    if row["systolic_bp"] > 140 or row["diastolic_bp"] > 90:
        risk_score += 1
    if row["systolic_bp"] > 160 or row["diastolic_bp"] > 100:
        risk_score += 2  # Severe hypertension
    
    if row["temperature"] > 38.0 or row["temperature"] < 36.0:
        risk_score += 2
    if row["temperature"] > 39.5:
        risk_score += 2  # High fever
    
    if row["spo2"] < 95:
        risk_score += 3
    if row["spo2"] < 90:
        risk_score += 3  # Critical hypoxia
    
    if row["age"] > 65:
        risk_score += 1
    if row["age"] > 75:
        risk_score += 1
    
    # Critical symptoms (high weight)
    critical_symptoms = ['chest_pain', 'shortness_of_breath', 'confusion', 'seizures', 
                        'loss_of_consciousness', 'bleeding', 'bloody_cough']
    for sym in critical_symptoms:
        if row.get(sym, 0):
            risk_score += 3
    
    # Moderate symptoms
    moderate_symptoms = ['fever', 'palpitations', 'irregular_heartbeat', 'severe_pain']
    for sym in moderate_symptoms:
        if row.get(sym, 0):
            risk_score += 2
    
    # Medical history impact
    serious_conditions = ['heart_disease', 'copd', 'cancer', 'stroke', 'kidney_disease']
    for cond in serious_conditions:
        if row.get(cond, 0):
            risk_score += 2
    
    # Total symptom count
    symptom_count = sum(row.get(s, 0) for s in SYMPTOM_OPTIONS)
    risk_score += min(symptom_count, 4)
    
    # Classify risk
    if risk_score <= 4:
        return "Low"
    if risk_score <= 9:
        return "Medium"
    return "High"


def generate_patient():
    """Generate a single patient with realistic symptom patterns."""
    # Demographics
    age = int(np.clip(np.random.normal(45, 20), 1, 100))
    gender = np.random.choice(["Male", "Female"])
    
    # Medical history (select 0-3 conditions)
    num_conditions = np.random.choice([0, 1, 2, 3], p=[0.4, 0.35, 0.15, 0.1])
    selected_conditions = np.random.choice(HISTORY_OPTIONS, size=min(num_conditions, len(HISTORY_OPTIONS)), replace=False)
    
    # Initialize all history flags
    history_dict = {cond: 1 if cond in selected_conditions else 0 for cond in HISTORY_OPTIONS}
    
    # Vitals (correlate with age and conditions)
    base_hr = 75
    base_sbp = 120
    base_dbp = 80
    
    # Adjust vitals based on conditions
    if history_dict.get('heart_disease', 0):
        base_hr += np.random.randint(10, 25)
        base_sbp += np.random.randint(10, 30)
    if history_dict.get('hypertension', 0):
        base_sbp += np.random.randint(15, 35)
        base_dbp += np.random.randint(10, 20)
    if age > 65:
        base_sbp += np.random.randint(5, 15)
    
    heart_rate = int(np.clip(np.random.normal(base_hr, 15), 40, 180))
    systolic_bp = int(np.clip(np.random.normal(base_sbp, 20), 80, 200))
    diastolic_bp = int(np.clip(np.random.normal(base_dbp, 12), 50, 130))
    temperature = round(np.clip(np.random.normal(36.8, 0.8), 35.0, 41.0), 1)
    spo2 = int(np.clip(np.random.normal(98, 3), 70, 100))
    
    # Symptoms: Start with baseline random symptoms
    symptom_dict = {s: 0 for s in SYMPTOM_OPTIONS}
    
    # 30% chance of having a symptom cluster
    if np.random.random() < 0.3:
        cluster_name = np.random.choice(list(SYMPTOM_CLUSTERS.keys()))
        cluster_symptoms = SYMPTOM_CLUSTERS[cluster_name]
        # Activate 2-4 symptoms from the cluster
        num_cluster_symptoms = np.random.randint(2, min(5, len(cluster_symptoms) + 1))
        for sym in np.random.choice(cluster_symptoms, size=num_cluster_symptoms, replace=False):
            if sym in SYMPTOM_OPTIONS:
                symptom_dict[sym] = 1
    
    # Add correlated symptoms based on medical history
    for condition in selected_conditions:
        if condition in HISTORY_SYMPTOM_CORRELATION:
            correlated_symptoms = HISTORY_SYMPTOM_CORRELATION[condition]
            # 60% chance to show correlated symptoms
            if np.random.random() < 0.6:
                num_correlated = np.random.randint(1, min(4, len(correlated_symptoms) + 1))
                for sym in np.random.choice(correlated_symptoms, size=num_correlated, replace=False):
                    if sym in SYMPTOM_OPTIONS:
                        symptom_dict[sym] = 1
    
    # Add some random symptoms (low noise for better signal)
    for sym in SYMPTOM_OPTIONS:
        if symptom_dict[sym] == 0 and np.random.random() < 0.02:
            symptom_dict[sym] = 1
    
    # Build patient row
    row = {
        "age": age,
        "gender": 1 if gender == "Male" else 0,
        "heart_rate": heart_rate,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "temperature": temperature,
        "spo2": spo2,
        **history_dict,
        **symptom_dict,
    }
    
    # Assign risk level
    risk = assign_risk(row)
    row["risk_level"] = risk
    
    return row


def main():
    print(f"Generating {N_SAMPLES} patient samples with realistic symptom patterns...")
    data = [generate_patient() for _ in range(N_SAMPLES)]
    
    df = pd.DataFrame(data)
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "patient_data.csv"
    df.to_csv(out_path, index=False)
    
    print(f"\n[DONE] Generated {len(df)} samples -> {out_path}")
    print(f"\nRISK DISTRIBUTION:")
    print(df["risk_level"].value_counts().sort_index())
    print(f"\nSAMPLE STATISTICS:")
    print(f"  - Avg symptoms per patient: {df[SYMPTOM_OPTIONS].sum(axis=1).mean():.1f}")
    print(f"  - Avg conditions per patient: {df[HISTORY_OPTIONS].sum(axis=1).mean():.1f}")
    print(f"  - Patients with clusters: {(df[SYMPTOM_OPTIONS].sum(axis=1) >= 3).sum()}")


if __name__ == "__main__":
    main()
