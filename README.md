# Loan Approval Prediction using Machine Learning

## Overview
This project applies Machine Learning techniques to predict loan approval outcomes for customers based on their financial and demographic information.  
By using algorithms like Logistic Regression, Random Forest, and Decision Tree, the model provides a data-driven approach to support financial institutions in making faster and more reliable lending decisions.

---

## Key Features
- Data Preprocessing – Cleaned, encoded, and normalized customer financial data.
- Machine Learning Models – Implemented Logistic Regression, Decision Tree, and Random Forest classifiers.
- Feature Engineering – Extracted and selected features that strongly impact loan approval (income, credit history, loan amount, etc.).
- Model Evaluation – Compared models using metrics like accuracy, precision, recall, and F1-score.
- Scalable Solution – Designed with adaptability to work with real-world datasets.

---

## Technical Architecture

### Tech Stack
- Languages: Python
- Libraries: Pandas, NumPy, Scikit-learn, Matplotlib/Seaborn
- Algorithms: Logistic Regression, Decision Tree, Random Forest
- Deployment (Optional): Flask/FastAPI + Docker

### Workflow
The following diagram illustrates the complete workflow:

![Workflow Diagram](resources/workflow_diagram_loan.png)

---

## Example Use Cases
- Automating loan approval process in banks.
- Assisting financial analysts with risk assessment.
- Supporting personal finance startups with instant loan eligibility checks.

---

## Business Impact
- Faster Processing – Reduced manual loan approval time significantly.
- Reduced Risk – Data-driven decisions help minimize default rates.
- Better Accuracy – Ensemble methods (Random Forest) improved prediction reliability.
- Real-World Value – Demonstrates practical application of AI/ML in the finance domain.

## Quickstart

```bash
# 1) Create environment & install deps
pip install -r requirements.txt

# 2) Generate synthetic dataset
python scripts/generate_synthetic_data.py

# 3) Train models and select best
python -m src.train

# 4) Run FastAPI for inference
uvicorn app.api:app --reload
# POST to http://127.0.0.1:8000/predict
```

## Example prediction payload

```json
{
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
```

Artifacts (best model and preprocessor) will be saved under `artifacts/`.