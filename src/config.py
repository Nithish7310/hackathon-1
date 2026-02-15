"""Configuration and constants for the smart triage system."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
DATA_PATH = DATA_DIR / "patient_data.csv"
MODEL_PATH = MODEL_DIR / "triage_model.joblib"
ENCODER_PATH = MODEL_DIR / "preprocessor.joblib"

# Risk levels
RISK_LEVELS = ["Low", "Medium", "High"]

# Department options (expanded)
DEPARTMENTS = [
    "General Medicine",
    "Cardiology",
    "Emergency",
    "Neurology",
    "Pulmonology",
    "Gastroenterology",
    "Orthopedics",
    "Dermatology",
    "Ophthalmology",
    "ENT (Ear, Nose & Throat)",
    "Nephrology",
    "Urology",
    "Rheumatology",
    "Psychiatry",
    "Infectious Disease",
]

# Symptom options (keys for model/form) – single source of truth
SYMPTOM_OPTIONS = [
    # Cardiovascular
    "chest_pain", "chest_tightness", "palpitations", "irregular_heartbeat", "leg_swelling", "cold_extremities",
    # Respiratory
    "shortness_of_breath", "cough", "wheezing", "bloody_cough", "rapid_breathing",
    # Neurological
    "headache", "dizziness", "confusion", "seizures", "loss_of_consciousness", "memory_loss", "tremors", "numbness_tingling",
    # Gastrointestinal
    "abdominal_pain", "nausea", "vomiting", "diarrhea", "constipation", "blood_in_stool", "loss_of_appetite", "heartburn", "difficulty_swallowing",
    # Musculoskeletal
    "back_pain", "joint_pain", "muscle_pain", "swelling_limbs",
    # ENT
    "sore_throat", "ear_pain", "runny_nose", "sinus_pressure",
    # Dermatological
    "skin_rash", "itching", "bruising", "pale_skin", "yellow_skin",
    # Ophthalmological
    "eye_pain", "vision_changes",
    # Urological
    "frequent_urination", "urinary_pain",
    # General/Systemic
    "fever", "fatigue", "weakness", "chills", "night_sweats", "unexplained_weight_loss", "dehydration",
    # Psychiatric
    "anxiety", "mood_changes", "sleep_problems",
    # Critical
    "bleeding", "difficulty_breathing_lying_down",
]

# Medical history options (keys)
HISTORY_OPTIONS = [
    "diabetes", "hypertension", "heart_disease", "asthma", "kidney_disease",
    "copd", "cancer", "stroke", "thyroid_disorder", "liver_disease",
    "depression", "anxiety_disorder", "arthritis", "obesity", "smoking", "alcohol_use"
]

# Symptom -> department hints (for recommendation logic)
SYMPTOM_DEPARTMENT_HINTS = {
    # Cardiology
    "chest_pain": "Cardiology",
    "palpitations": "Cardiology",
    "chest_tightness": "Cardiology",
    "irregular_heartbeat": "Cardiology",
    "leg_swelling": "Cardiology",
    "cold_extremities": "Cardiology",
    "difficulty_breathing_lying_down": "Cardiology",
    # Pulmonology
    "shortness_of_breath": "Pulmonology",
    "cough": "Pulmonology",
    "wheezing": "Pulmonology",
    "bloody_cough": "Pulmonology",
    "rapid_breathing": "Pulmonology",
    "asthma": "Pulmonology",
    "copd": "Pulmonology",
    # Neurology
    "headache": "Neurology",
    "confusion": "Neurology",
    "dizziness": "Neurology",
    "numbness_tingling": "Neurology",
    "seizures": "Neurology",
    "loss_of_consciousness": "Neurology",
    "memory_loss": "Neurology",
    "tremors": "Neurology",
    "stroke": "Neurology",
    # Gastroenterology
    "abdominal_pain": "Gastroenterology",
    "nausea": "Gastroenterology",
    "vomiting": "Gastroenterology",
    "diarrhea": "Gastroenterology",
    "constipation": "Gastroenterology",
    "difficulty_swallowing": "Gastroenterology",
    "blood_in_stool": "Gastroenterology",
    "loss_of_appetite": "Gastroenterology",
    "heartburn": "Gastroenterology",
    "liver_disease": "Gastroenterology",
    # Orthopedics / Rheumatology
    "back_pain": "Orthopedics",
    "joint_pain": "Rheumatology",
    "muscle_pain": "Orthopedics",
    "swelling_limbs": "Rheumatology",
    "arthritis": "Rheumatology",
    # ENT
    "sore_throat": "ENT (Ear, Nose & Throat)",
    "ear_pain": "ENT (Ear, Nose & Throat)",
    "runny_nose": "ENT (Ear, Nose & Throat)",
    "sinus_pressure": "ENT (Ear, Nose & Throat)",
    # Dermatology
    "skin_rash": "Dermatology",
    "itching": "Dermatology",
    "bruising": "Dermatology",
    "pale_skin": "Dermatology",
    "yellow_skin": "Dermatology",
    # Ophthalmology
    "eye_pain": "Ophthalmology",
    "vision_changes": "Ophthalmology",
    # Urology / Nephrology
    "frequent_urination": "Urology",
    "urinary_pain": "Urology",
    "kidney_disease": "Nephrology",
    # Psychiatry
    "anxiety": "Psychiatry",
    "mood_changes": "Psychiatry",
    "sleep_problems": "Psychiatry",
    "depression": "Psychiatry",
    "anxiety_disorder": "Psychiatry",
    # General / Infectious / Emergency
    "fever": "Infectious Disease",
    "fatigue": "General Medicine",
    "weakness": "General Medicine",
    "bleeding": "Emergency",
    "chills": "Infectious Disease",
    "night_sweats": "Infectious Disease",
    "unexplained_weight_loss": "General Medicine",
    "dehydration": "Emergency",
    # Oncology
    "cancer": "General Medicine",
    # Endocrinology
    "thyroid_disorder": "General Medicine",
    # Lifestyle
    "obesity": "General Medicine",
    "smoking": "General Medicine",
    "alcohol_use": "General Medicine",
}

# Feature names for display (vitals, history, symptoms)
FEATURE_DISPLAY_NAMES = {
    # Vitals
    "age": "Age",
    "gender": "Gender",
    "heart_rate": "Heart Rate",
    "systolic_bp": "Systolic BP",
    "diastolic_bp": "Diastolic BP",
    "temperature": "Body Temperature",
    "spo2": "Oxygen Saturation (SpO2)",
    # Medical History
    "diabetes": "Diabetes",
    "hypertension": "Hypertension",
    "heart_disease": "Heart Disease",
    "asthma": "Asthma",
    "kidney_disease": "Kidney Disease",
    "copd": "COPD",
    "cancer": "Cancer",
    "stroke": "Stroke History",
    "thyroid_disorder": "Thyroid Disorder",
    "liver_disease": "Liver Disease",
    "depression": "Depression",
    "anxiety_disorder": "Anxiety Disorder",
    "arthritis": "Arthritis",
    "obesity": "Obesity",
    "smoking": "Smoking",
    "alcohol_use": "Alcohol Use",
    # Cardiovascular Symptoms
    "chest_pain": "Chest Pain",
    "chest_tightness": "Chest Tightness",
    "palpitations": "Palpitations",
    "irregular_heartbeat": "Irregular Heartbeat",
    "leg_swelling": "Leg Swelling",
    "cold_extremities": "Cold Extremities",
    "difficulty_breathing_lying_down": "Difficulty Breathing When Lying Down",
    # Respiratory Symptoms
    "shortness_of_breath": "Shortness of Breath",
    "cough": "Cough",
    "wheezing": "Wheezing",
    "bloody_cough": "Bloody Cough",
    "rapid_breathing": "Rapid Breathing",
    # Neurological Symptoms
    "headache": "Headache",
    "dizziness": "Dizziness",
    "confusion": "Confusion",
    "seizures": "Seizures",
    "loss_of_consciousness": "Loss of Consciousness",
    "memory_loss": "Memory Loss",
    "tremors": "Tremors",
    "numbness_tingling": "Numbness / Tingling",
    # Gastrointestinal Symptoms
    "abdominal_pain": "Abdominal Pain",
    "nausea": "Nausea",
    "vomiting": "Vomiting",
    "diarrhea": "Diarrhea",
    "constipation": "Constipation",
    "blood_in_stool": "Blood in Stool",
    "loss_of_appetite": "Loss of Appetite",
    "heartburn": "Heartburn",
    "difficulty_swallowing": "Difficulty Swallowing",
    # Musculoskeletal Symptoms
    "back_pain": "Back Pain",
    "joint_pain": "Joint Pain",
    "muscle_pain": "Muscle Pain",
    "swelling_limbs": "Swelling (Limbs)",
    # ENT Symptoms
    "sore_throat": "Sore Throat",
    "ear_pain": "Ear Pain",
    "runny_nose": "Runny Nose",
    "sinus_pressure": "Sinus Pressure",
    # Dermatological Symptoms
    "skin_rash": "Skin Rash",
    "itching": "Itching",
    "bruising": "Bruising",
    "pale_skin": "Pale Skin",
    "yellow_skin": "Yellow Skin (Jaundice)",
    # Ophthalmological Symptoms
    "eye_pain": "Eye Pain",
    "vision_changes": "Vision Changes",
    # Urological Symptoms
    "frequent_urination": "Frequent Urination",
    "urinary_pain": "Urinary Pain",
    # General/Systemic Symptoms
    "fever": "Fever",
    "fatigue": "Fatigue",
    "weakness": "Weakness",
    "chills": "Chills",
    "night_sweats": "Night Sweats",
    "unexplained_weight_loss": "Unexplained Weight Loss",
    "dehydration": "Dehydration",
    # Psychiatric Symptoms
    "anxiety": "Anxiety",
    "mood_changes": "Mood Changes",
    "sleep_problems": "Sleep Problems",
    # Critical Symptoms
    "bleeding": "Unusual Bleeding",
}
