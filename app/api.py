
from fastapi import FastAPI
from pydantic import BaseModel, validator
from typing import Optional
from src.infer import load_model, predict_one

app = FastAPI(title="Loan Approval Prediction API")

class LoanApplication(BaseModel):
    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str
    Credit_History: str
    Property_Area: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float

    @validator('*', pre=True)
    def convert_numeric(cls, v, field):
        if field.type_ in (float, int):
            try:
                return float(v)
            except Exception:
                return v
        return v

model = None

@app.on_event("startup")
def load():
    global model
    model = load_model()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(app_input: LoanApplication):
    result = predict_one(model, app_input.dict())
    return result
