"""CRISP-DM Phase 4: Modeling. Adds one feature-engineering step at a time (validation set only)."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import (BLUE, MODELS, PCA, SEED, Pipeline, SelectKBest, baseline_pipeline, engineered_pipeline,
                    load_split, lr, make_prep, mi_score, prepare, save_figure, save_table, scores)

train, val = load_split("train"), load_split("validation")
y_tr, y_va = train.target, val.target
rows = []


def log(step, pipe, Xtr, Xva):
    pipe.fit(Xtr, y_tr)
    rows.append({"Step": step, **scores(y_va, pipe.predict_proba(Xva)[:, 1]),
                 "Iterations": int(pipe[-1].n_iter_[0])})
    print(f"{step}: ROC-AUC {rows[-1]['ROC_AUC']:.3f}")
    return pipe


baseline = log("0. Baseline (original features)", baseline_pipeline(train), train, val)
A, B = prepare(train, create=False), prepare(val, create=False)
log("1. Encoding and ICD-9 grouping", Pipeline([("prep", make_prep(A, scale=False)), ("model", lr())]), A, B)
C, D = prepare(train, create=False, impute=False), prepare(val, create=False, impute=False)
log("1b. Comparison: drop columns with gaps", Pipeline([("prep", make_prep(C, scale=False)), ("model", lr())]), C, D)
log("2. Standardization", Pipeline([("prep", make_prep(A)), ("model", lr())]), A, B)
Xtr, Xva = prepare(train), prepare(val)
log("3. Feature creation (3 features)", Pipeline([("prep", make_prep(Xtr)), ("model", lr())]), Xtr, Xva)

# Keep the smallest k whose validation ROC-AUC is within 0.005 of the best.
auc = {}
for k in [10, 20, 40, 60, 100, "all"]:
    p = engineered_pipeline(Xtr, k, smote=False).fit(Xtr, y_tr)
    auc[k] = roc_auc_score(y_va, p.predict_proba(Xva)[:, 1])
best_k = min(k for k, v in auc.items() if k != "all" and v >= max(auc.values()) - 0.005)
save_table(pd.Series(auc, name="Validation ROC-AUC").rename_axis("k").round(4), "04_feature_count_search.csv")
print("Selected k =", best_k)

no_smote = log(f"4. Feature selection (k = {best_k})", engineered_pipeline(Xtr, best_k, smote=False), Xtr, Xva)
log("5. Comparison: PCA (95% variance)", Pipeline([("prep", make_prep(Xtr)),
    ("pca", PCA(n_components=0.95, random_state=SEED)), ("model", lr())]), Xtr, Xva)
final = log("6. SMOTE (final pipeline)", engineered_pipeline(Xtr, best_k, smote=True), Xtr, Xva)
save_table(pd.DataFrame(rows).set_index("Step").round(4), "04_validation_steps.csv")

names = pd.Series(final["prep"].get_feature_names_out()).str.replace(r"^(cat_mode|cat_flag|num)__", "", regex=True)
keep = final["sel"].get_support()
features = pd.DataFrame({"Feature": names[keep].values, "MI score": final["sel"].scores_[keep],
                         "Coefficient": final["model"].coef_[0]}).sort_values("MI score", ascending=False)
save_table(features.round(4), "04_selected_features.csv", index=False)
fig, ax = plt.subplots(figsize=(6.5, 4))
features.head(15).set_index("Feature")["MI score"].sort_values().plot.barh(ax=ax, color=BLUE)
ax.set(xlabel="Mutual information with 30-day readmission", ylabel="")
save_figure("04_selected_features.png")

for name, model in [("baseline", baseline), ("engineered_no_smote", no_smote), ("engineered_smote", final)]:
    joblib.dump(model, MODELS / f"{name}.joblib")
