# Better Prompts for Smart Triage System

Use these prompts when describing your project to teammates, judges, AI assistants, or in documentation.

---

## 1. Short project summary (e.g. hackathon form, Slack, email)

**Prompt:**
```
AI-Powered Smart Triage System: A Streamlit app that predicts patient risk level (Low / Medium / High) and recommends the right medical department from symptoms, vital signs (heart rate, BP, temperature, SpO2), age, gender, and medical history. Uses XGBoost with SHAP explainability so clinicians can see which features drove each prediction. Built for demo; not a substitute for professional medical judgment.
```

---

## 2. Full project context (for Cursor / ChatGPT / Claude)

**Prompt:**
```
This is an AI-powered Smart Triage System (hackathon project).

**What it does:**
- Web app (Streamlit) where staff enter patient info: age, gender, vitals (heart rate, systolic/diastolic BP, temperature, SpO2), multi-select symptoms (e.g. fever, chest_pain, headache, shortness_of_breath), and medical history (diabetes, hypertension, heart_disease, asthma, kidney_disease).
- Model predicts risk level: Low / Medium / High (XGBoost, trained on synthetic patient_data.csv).
- Recommends department: General Medicine, Cardiology, Emergency, Neurology, Pulmonology, or Gastroenterology (from risk + symptom/history hints in src/department_mapping.py).
- Shows risk probabilities and explainable insights via SHAP (or fallback feature importance) so users see which features pushed the prediction.

**Tech stack:** Python, Streamlit, XGBoost, SHAP, pandas. Preprocessing in src/preprocessing.py; model train/predict in src/model.py; SHAP in src/explainer.py; config in src/config.py. Run: generate data → train model (sidebar or CLI) → streamlit run app.py.

**Disclaimer:** Demo only; not for real clinical use.
```

---

## 3. “Help me code” prompt (for AI assistant in this repo)

**Prompt:**
```
I'm working on the Smart Triage System in this repo: Streamlit app (app.py) that uses XGBoost to predict patient risk (Low/Medium/High) and recommend a department. Data is in data/patient_data.csv; model and preprocessor are in src/model.py and src/preprocessing.py; SHAP explainer in src/explainer.py; department logic in src/department_mapping.py. When suggesting changes, keep the same input fields and risk levels, and preserve explainability (SHAP or feature importance).
```

---

## 4. Demo / pitch (for judges or stakeholders)

**Prompt:**
```
Our project is an AI-Powered Smart Triage System for emergency or outpatient settings.

**Problem:** Triage staff need quick, consistent risk assessment and department routing.

**Solution:** A simple web app where they enter vitals and symptoms. The system returns:
- A clear risk level (Low / Medium / High) with confidence
- A recommended department (Cardiology, Emergency, Neurology, etc.)
- Explainable insights: which factors (e.g. chest pain, low SpO2) most influenced the prediction, using SHAP

**Tech:** XGBoost classifier trained on patient data, with SHAP for interpretability. Built with Python and Streamlit. We use synthetic data for the demo; in production it would use real (anonymized) triage data.

**Why it matters:** Faster, more consistent triage and transparency for clinicians—they can see why the model said “High risk” or “Cardiology.”
```

---

## 5. One-liner (for links, bios, README first line)

**Prompt:**
```
Smart Triage System: Predict patient risk level and recommend department from vitals and symptoms, with XGBoost and SHAP explainability. [Streamlit app link]
```

---

Copy the one that fits your situation (form, AI chat, or pitch). Replace `[Streamlit app link]` with: https://triage-ai-system.streamlit.app
