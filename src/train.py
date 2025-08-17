
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score

from src.config import TRAIN_CSV, PREPROCESSOR_PATH, BEST_MODEL_PATH, METRICS_JSON, REPORT_TXT
from src.preprocess import build_preprocessor, split_features_target
from src.data_utils import load_csv, train_val_split

MODELS = {
    "logreg": LogisticRegression(max_iter=1000, n_jobs=None),
    "decision_tree": DecisionTreeClassifier(random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1),
}

def main():
    print(f"Loading data from {TRAIN_CSV}")
    df = load_csv(str(TRAIN_CSV))
    X, y = split_features_target(df)

    X_train, X_val, y_train, y_val = train_val_split(X, y)

    preprocessor = build_preprocessor()

    metrics = {}
    best_auc = -1.0
    best_name = None
    best_pipeline = None
    report_lines = []

    for name, model in MODELS.items():
        print(f"Training model: {name}")
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
        print(f"{name} CV ROC-AUC: {cv_auc:.4f}")
        pipe.fit(X_train, y_train)

        y_prob = pipe.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc = roc_auc_score(y_val, y_prob)
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)

        cr = classification_report(y_val, y_pred)

        metrics[name] = {
            "cv_roc_auc": float(cv_auc),
            "val_roc_auc": float(auc),
            "val_accuracy": float(acc),
            "val_precision": float(prec),
            "val_recall": float(rec),
            "val_f1": float(f1),
        }
        report_section = f"""
=== {name} ===
CV ROC-AUC: {cv_auc:.4f}
Validation:
  ROC-AUC: {auc:.4f}
  Accuracy: {acc:.4f}
  Precision: {prec:.4f}
  Recall: {rec:.4f}
  F1-score: {f1:.4f}

Classification Report:
{cr}
"""
        report_lines.append(report_section)

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipeline = pipe

    # Persist artifacts
    Path(PREPROCESSOR_PATH).parent.mkdir(parents=True, exist_ok=True)
    # The preprocessor is inside the pipeline; still save it separately for clarity
    joblib.dump(best_pipeline.named_steps["preprocessor"], PREPROCESSOR_PATH)
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    with open(METRICS_JSON, "w") as f:
        json.dump({"best_model": best_name, "metrics": metrics}, f, indent=2)

    with open(REPORT_TXT, "w") as f:
        f.write("\n".join(report_lines))
        f.write(f"\n\nSelected best model: {best_name} (val ROC-AUC={best_auc:.4f})\n")

    print(f"Saved best model to {BEST_MODEL_PATH}")
    print(f"Saved preprocessor to {PREPROCESSOR_PATH}")
    print(f"Saved metrics to {METRICS_JSON}")
    print(f"Saved report to {REPORT_TXT}")
    print(f"Best model: {best_name} with val ROC-AUC={best_auc:.4f}")

if __name__ == "__main__":
    main()
