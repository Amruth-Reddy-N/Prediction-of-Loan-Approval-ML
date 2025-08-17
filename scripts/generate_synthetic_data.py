
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N = 1200

def random_choice(a):
    return np.random.choice(a, size=N)

Gender = random_choice(["Male", "Female"])
Married = random_choice(["Yes", "No"])
Dependents = random_choice(["0", "1", "2", "3+"])
Education = random_choice(["Graduate", "Not Graduate"])
Self_Employed = random_choice(["Yes", "No"])
Credit_History = random_choice(["0", "1"])
Property_Area = random_choice(["Urban", "Semiurban", "Rural"])

ApplicantIncome = np.random.gamma(shape=5., scale=800., size=N).astype(int) + 1500
CoapplicantIncome = np.random.gamma(shape=3., scale=500., size=N).astype(int)
LoanAmount = np.random.gamma(shape=4., scale=30., size=N).astype(int) + 50  # thousands
Loan_Amount_Term = np.random.choice([180, 240, 300, 360], size=N, p=[0.2, 0.2, 0.3, 0.3])

# Heuristic approval probability
score = (
    (ApplicantIncome / 10000)
    + (CoapplicantIncome / 8000)
    - (LoanAmount / 400)
    + (Loan_Amount_Term / 600)
    + (Credit_History == "1") * 1.2
    + (Education == "Graduate") * 0.2
    + (Married == "Yes") * 0.1
)

prob_approve = 1 / (1 + np.exp(-score + 2.5))
Loan_Status = (np.random.rand(N) < prob_approve).astype(int)

df = pd.DataFrame({
    "Gender": Gender,
    "Married": Married,
    "Dependents": Dependents,
    "Education": Education,
    "Self_Employed": Self_Employed,
    "Credit_History": Credit_History,
    "Property_Area": Property_Area,
    "ApplicantIncome": ApplicantIncome,
    "CoapplicantIncome": CoapplicantIncome,
    "LoanAmount": LoanAmount,
    "Loan_Amount_Term": Loan_Amount_Term,
    "Loan_Status": Loan_Status
})

out_path = Path(__file__).resolve().parents[1] / "data" / "loan_applications.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False)
print(f"Wrote synthetic dataset to {out_path}")
