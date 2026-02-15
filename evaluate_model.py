import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
import sys
import numpy as np

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import load_model
from src.preprocessing import load_data, preprocess_train

def evaluate_ai():
    print("Checking AI Model Accuracy...")
    
    try:
        model, preprocessor = load_model()
        df = load_data()
        
        # Preprocess the data
        X, y, _ = preprocess_train(df)
        
        # Filter to only the features the model was trained on
        feature_cols = preprocessor.get('feature_columns', [])
        if feature_cols:
            X = X[feature_cols]
        
        predictions = model.predict(X)
        acc = accuracy_score(y, predictions)
        
        label_encoder = preprocessor['label_encoder']
        target_names = label_encoder.classes_
        
        print(f"\nOverall System Accuracy: {acc*100:.1f}%")
        print("\nDetailed Performance Report:")
        print("-" * 30)
        report = classification_report(y, predictions, target_names=target_names)
        print(report)
        
        print("\nTerminology Note:")
        print(" - Accuracy: How often the model is correct overall.")
        print(" - Precision: When the model says 'High Risk', how often it's right.")
        print(" - Recall: How many of the actual 'High Risk' patients were caught.")
        
    except FileNotFoundError:
        print("Error: Model files not found. Please train your model first.")
    except Exception as e:
        print(f"Error during evaluation: {e}")

if __name__ == "__main__":
    evaluate_ai()
