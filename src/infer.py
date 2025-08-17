
from typing import Dict, Any
import joblib
import numpy as np
import pandas as pd

from src.config import BEST_MODEL_PATH

FEATURE_ORDER = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed", "Credit_History", "Property_Area",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"
]

def load_model():
    return joblib.load(BEST_MODEL_PATH)

def predict_one(model, payload: Dict[str, Any]) -> Dict[str, Any]:
    # Validate fields and create a DataFrame with proper order
    x = {k: payload[k] for k in FEATURE_ORDER}
    X_df = pd.DataFrame([x])
    proba = model.predict_proba(X_df)[:, 1][0]
    pred = int(proba >= 0.5)
    return {"prediction": pred, "probability_approved": float(proba)}

if __name__ == "__main__":
    # Example payload
    example = {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "1",
        "Education": "Graduate",
        "Self_Employed": "No",
        "Credit_History": "1",
        "Property_Area": "Urban",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 150,
        "Loan_Amount_Term": 360
    }
    model = load_model()
    print(predict_one(model, example))
