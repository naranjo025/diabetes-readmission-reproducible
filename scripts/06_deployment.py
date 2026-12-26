"""CRISP-DM Phase 6: Deployment (demonstration only, not for clinical use).

Scores a CSV of patients with the saved models:
    python scripts/06_deployment.py --input data/processed/test.csv --rows 10
"""
import argparse
import joblib
import pandas as pd
from common import MODELS, ROOT, THRESHOLD, prepare, read, save_table

ap = argparse.ArgumentParser()
ap.add_argument("--input", default=str(ROOT / "data" / "processed" / "test.csv"))
ap.add_argument("--rows", type=int, default=10, help="number of rows to score (0 = all)")
args = ap.parse_args()

patients = read(args.input)
patients = patients.head(args.rows) if args.rows else patients
X = prepare(patients)
risk = joblib.load(MODELS / "engineered_no_smote.joblib").predict_proba(X)[:, 1]
score = joblib.load(MODELS / "engineered_smote.joblib").predict_proba(X)[:, 1]
save_table(pd.DataFrame({"Row": range(1, len(X) + 1),
                         "Estimated risk (no SMOTE)": risk.round(3),
                         "Flag for follow-up (SMOTE model)": score >= THRESHOLD}), "06_example_scores.csv", index=False)
