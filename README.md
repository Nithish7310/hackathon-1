# AI-Powered Smart Triage System

Predicts patient risk levels (Low / Medium / High) and recommends the appropriate medical department based on symptoms, medical history, and vital signs. Includes **explainable insights** via SHAP and feature importance.

## Features

- **Input**: Symptoms, basic medical history, vital signs (heart rate, BP, temperature, SpO2), age, gender
- **Output**: Risk level classification, department recommendation, probability breakdown, and feature impact (SHAP)
- **Tech**: Python, XGBoost (or Random Forest), SHAP, Streamlit

## Setup

```bash
pip install -r requirements.txt
```

## Quick Start

1. **Generate sample dataset** (synthetic patient data):
   ```bash
   python data/generate_data.py
   ```

2. **Train the model** (or use "Train / Retrain model" in the app sidebar):
   ```bash
   python -c "from src.model import train_model; train_model(use_xgboost=True)"
   ```

3. **Run the web app**:
   ```bash
   streamlit run app.py
   ```

4. In the UI: enter patient details, select symptoms and history, then click **Predict risk & recommend department**. View risk level, recommended department, probabilities, and explainable feature impacts.

## Project Structure

- `app.py` – Streamlit UI (inputs, prediction, explanations)
- `data/generate_data.py` – Synthetic dataset generation
- `data/patient_data.csv` – Generated training data
- `src/config.py` – Paths, risk levels, departments, feature names
- `src/preprocessing.py` – Load, scale, encode; train/inference preprocessing
- `src/model.py` – XGBoost (or RF) training, prediction, feature importance
- `src/explainer.py` – SHAP explainer and per-prediction explanations
- `src/department_mapping.py` – Map risk + symptoms to department
- `models/` – Saved model and preprocessor (created after training)

## Disclaimer

This is a **demonstration project**. It is not a substitute for professional medical judgment or clinical triage protocols.
