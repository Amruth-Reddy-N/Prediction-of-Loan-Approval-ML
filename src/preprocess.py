
from typing import List, Tuple
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

CATEGORICAL_COLS = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed", "Credit_History", "Property_Area"
]
NUMERIC_COLS = [
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"
]

TARGET_COL = "Loan_Status"

def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df[CATEGORICAL_COLS + NUMERIC_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y

def build_preprocessor() -> ColumnTransformer:
    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_pipeline, CATEGORICAL_COLS),
            ("num", num_pipeline, NUMERIC_COLS),
        ]
    )
    return preprocessor
