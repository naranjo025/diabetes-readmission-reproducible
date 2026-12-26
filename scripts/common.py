"""Shared settings and reusable functions for every CRISP-DM module."""
import os
import warnings
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
THRESHOLD = 0.5
ROOT = Path(__file__).resolve().parents[1]
RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"
FIGURES, TABLES, MODELS = (ROOT / "outputs" / d for d in ("figures", "tables", "models"))
for folder in (PROCESSED, FIGURES, TABLES, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#666666"      # color-blind-safe palette
sns.set_theme(style="whitegrid", font="serif")

EXPIRED = [11, 19, 20, 21]      # discharge codes meaning the patient died
HOSPICE = [13, 14]              # discharged to hospice
UNUSED = ["weight", "examide", "citoglipton"]   # 96.9% missing; two drugs never prescribed
MEDS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
        "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
        "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "insulin",
        "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
        "metformin-rosiglitazone", "metformin-pioglitazone"]
AGE_ORDER = [f"[{10 * i}-{10 * (i + 1)})" for i in range(10)]


# ---------- Reading and writing ----------
def read(path):
    """'?' means missing. The text 'None' means 'test not performed', so it is kept."""
    return pd.read_csv(path, na_values="?", keep_default_na=False, low_memory=False)


def load_split(name):
    return read(PROCESSED / f"{name}.csv")


def save_table(df, name, index=True):
    df.to_csv(TABLES / name, index=index, lineterminator="\n")
    print(f"saved outputs/tables/{name}")


def save_figure(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=200)
    plt.close()
    print(f"saved outputs/figures/{name}")


# ---------- Feature engineering ----------
def icd9_group(code):
    """Group an ICD-9 code into the nine categories of Strack et al. (2014)."""
    if pd.isna(code):
        return np.nan
    if code.startswith(("V", "E")):
        return "Other"
    v = float(code)
    if 390 <= v <= 459 or v == 785: return "Circulatory"
    if 460 <= v <= 519 or v == 786: return "Respiratory"
    if 520 <= v <= 579 or v == 787: return "Digestive"
    if int(v) == 250: return "Diabetes"
    if 800 <= v <= 999: return "Injury"
    if 710 <= v <= 739: return "Musculoskeletal"
    if 580 <= v <= 629 or v == 788: return "Genitourinary"
    if 140 <= v <= 239: return "Neoplasms"
    return "Other"


def prepare(d, create=True, impute=True):
    """Row-wise preparation only. Nothing here is learned from the data."""
    d = d.drop(columns=[c for c in ["target", *UNUSED] if c in d]).copy()
    for c in ["diag_1", "diag_2", "diag_3"]:
        d[c] = d[c].map(icd9_group)
    for c in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        d[c] = d[c].astype(str)                                   # codes, not quantities
    d["age"] = d.age.map({a: i for i, a in enumerate(AGE_ORDER)})  # ordered groups
    if create:
        d["total_prior_visits"] = d.number_outpatient + d.number_emergency + d.number_inpatient
        d["n_med_changes"] = d[MEDS].isin(["Up", "Down"]).sum(axis=1)
        d["meds_x_days"] = d.num_medications * d.time_in_hospital
    if not impute:
        d = d.drop(columns=["race", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"])
    return d


def make_prep(X, scale=True):
    """Imputation, encoding, and scaling. Fitted on training data only, inside a pipeline."""
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    mode = [c for c in ["race", "diag_1", "diag_2", "diag_3"] if c in cat]
    flag = [c for c in cat if c not in mode]
    ohe = partial(OneHotEncoder, handle_unknown="infrequent_if_exist",
                  min_frequency=0.005, sparse_output=False)
    return ColumnTransformer([
        ("cat_mode", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", ohe())]), mode),
        ("cat_flag", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                               ("ohe", ohe())]), flag),
        ("num", StandardScaler() if scale else "passthrough", num)])


# ---------- Models ----------
def lr():
    return LogisticRegression(max_iter=5000, random_state=SEED)


def mi_score(X, y):
    """Mutual information; columns with two values are treated as discrete."""
    disc = np.array([len(np.unique(X[:, j])) <= 2 for j in range(X.shape[1])])
    return mutual_info_classif(X, y, discrete_features=disc, random_state=SEED)


def baseline_pipeline(train):
    cat = [c for c in train.columns if not pd.api.types.is_numeric_dtype(train[c])]
    num = [c for c in train.columns if c not in cat + ["target"]]
    return Pipeline([
        ("prep", ColumnTransformer([
            ("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Missing")),
                              ("codes", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                       unknown_value=-1))]), cat),
            ("num", "passthrough", num)])),
        ("model", lr())])


def engineered_pipeline(X, k, smote):
    steps = [("prep", make_prep(X)), ("sel", SelectKBest(mi_score, k=k))]
    if smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    return Pipeline(steps + [("model", lr())])


def scores(y, p, thr=THRESHOLD):
    pred = (np.asarray(p) >= thr).astype(int)
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred), F1=f1_score(y, pred),
                ROC_AUC=roc_auc_score(y, p), Brier=brier_score_loss(y, p))
