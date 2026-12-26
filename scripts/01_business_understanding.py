"""CRISP-DM Phase 1: Business Understanding. Records the goal, questions, and success criteria."""
import json
from common import SEED, THRESHOLD, TABLES

definition = {
    "problem": "Hospitals need to know which patients with diabetes are likely to be readmitted within "
               "30 days, but published models often overstate how well they would work on new patients.",
    "goal": "Measure how each feature-engineering step changes a logistic regression readmission model.",
    "outcome": "1 = readmitted within 30 days ('<30'); 0 = readmitted later or not at all",
    "research_questions": {
        "RQ1": "To what extent does the feature-engineering pipeline improve F1 over the original features?",
        "RQ2": "To what extent does SMOTE change recall, precision, and calibration?"},
    "success_criteria": ["Higher test ROC-AUC than the baseline",
                         "Brier score reported next to recall, so lost calibration is visible",
                         "Results reported by race, gender, and age group"],
    "leakage_rules": ["One hospital stay per patient",
                      "Imputation, encoding, scaling, selection, and SMOTE learned from training data only",
                      "Test set used once, after all choices are made"],
    "random_seed": SEED, "threshold": THRESHOLD}

(TABLES / "01_project_definition.json").write_text(json.dumps(definition, indent=2) + "\n", encoding="utf-8")
print("saved outputs/tables/01_project_definition.json")
