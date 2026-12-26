"""CRISP-DM Phase 5: Evaluation. One look at the test set: performance, calibration, tests, and fairness."""
from functools import partial
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (ConfusionMatrixDisplay, brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from common import (BLUE, GREY, MODELS, ORANGE, SEED, THRESHOLD, load_split, prepare, save_figure,
                    save_table, scores)

MIN_EVENTS = 100        # groups with fewer readmissions are reported but marked as unreliable
test = load_split("test")
y, X = test.target.values, prepare(test)
LABELS = {"baseline": "Baseline", "engineered_no_smote": "Engineered, no SMOTE",
          "engineered_smote": "Engineered with SMOTE"}
probs = {k: joblib.load(MODELS / f"{k}.joblib").predict_proba(test if k == "baseline" else X)[:, 1] for k in LABELS}

# ---------- Performance ----------
rows = []
for k, p in probs.items():
    tn, fp, fn, tp = confusion_matrix(y, p >= THRESHOLD).ravel()
    rows.append({"Model": LABELS[k], **scores(y, p), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                 "Mean predicted risk": p.mean()})
rows.append({"Model": "Reference: same average risk for everyone", "Brier": brier_score_loss(y, np.full(len(y), y.mean())),
             "Mean predicted risk": y.mean()})
table = pd.DataFrame(rows).set_index("Model")
table[["TP", "FP", "FN", "TN"]] = table[["TP", "FP", "FN", "TN"]].astype("Int64")
save_table(table.round(4), "05_test_performance.csv")
print(table.round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, (k, p) in zip(axes, probs.items()):
    ConfusionMatrixDisplay(confusion_matrix(y, p >= THRESHOLD), display_labels=["Not <30", "<30"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(LABELS[k], fontsize=10); ax.grid(False)
save_figure("05_confusion_matrices.png")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for (k, p), color, style in zip(probs.items(), [GREY, BLUE, ORANGE], [":", "-", "--"]):
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, style, color=color, label=f"{LABELS[k]} (AUC = {roc_auc_score(y, p):.3f})")
    if k != "baseline":
        obs, pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax[1].plot(pred, obs, style, marker="o", ms=4, color=color, label=LABELS[k])
ax[0].plot([0, 1], [0, 1], color="lightgrey"); ax[1].plot([0, 1], [0, 1], color="lightgrey", label="Perfect calibration")
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
ax[1].set(xlabel="Predicted risk", ylabel="Observed readmission rate", title="Calibration", xlim=(0, .9), ylim=(0, .9))
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
save_figure("05_roc_and_calibration.png")


# ---------- Paired bootstrap tests ----------
def boot(metric, pa, pb, n=1000):
    rng, d = np.random.default_rng(SEED), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(metric(y[i], pb[i]) - metric(y[i], pa[i]))
    return np.array(d)


def label(metric):
    return lambda t, p: metric(t, (p >= THRESHOLD).astype(int))


b, e0, e1 = probs.values()
tests = []
for name, metric, pa, pb, sided in [
        ("RQ1: F1, final minus baseline", label(f1_score), b, e1, 1),
        ("RQ1: ROC-AUC, final minus baseline", roc_auc_score, b, e1, 1),
        ("RQ1: ROC-AUC, no SMOTE minus baseline", roc_auc_score, b, e0, 1),
        ("RQ2: Recall, SMOTE minus no SMOTE", label(recall_score), e0, e1, 2),
        ("RQ2: Precision, SMOTE minus no SMOTE", label(partial(precision_score, zero_division=0)), e0, e1, 2),
        ("RQ2: Brier, SMOTE minus no SMOTE", brier_score_loss, e0, e1, 2),
        ("RQ2: ROC-AUC, SMOTE minus no SMOTE", roc_auc_score, e0, e1, 2)]:
    d = boot(metric, pa, pb)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = (d <= 0).mean() if sided == 1 else min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    tests.append({"Comparison": name, "Difference": d.mean(), "CI low": lo, "CI high": hi,
                  "p": "<.001" if p < .001 else f"{p:.3f}", "Sided": sided})
save_table(pd.DataFrame(tests).round(4), "05_hypothesis_tests.csv", index=False)
print(pd.DataFrame(tests).round(4).to_string())


# ---------- Fairness by group ----------
def wilson(x, n, z=1.96):
    if n == 0: return np.nan, np.nan
    q, den = x / n, 1 + z * z / n
    mid, half = (q + z * z / (2 * n)) / den, z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


groups = pd.DataFrame({"Race": test.race.fillna("Not recorded"), "Gender": test.gender,
                       "Age": pd.cut(test.age.map(lambda a: int(a[1:].split("-")[0])), [-1, 49, 69, 100],
                                     labels=["Under 50", "50-69", "70 and over"]).astype(str)})
flag, rows = e1 >= THRESHOLD, []
for var in groups:
    for g in sorted(groups[var].unique()):
        m = (groups[var] == g).values
        pos, neg = m & (y == 1), m & (y == 0)
        lo, hi = wilson((flag & pos).sum(), pos.sum())
        rows.append({"Variable": var, "Group": g, "Patients": m.sum(), "Readmitted": pos.sum(),
                     "Observed rate": y[m].mean(), "Flagged rate": flag[m].mean(),
                     "Recall": flag[pos].mean(), "Recall CI low": lo, "Recall CI high": hi,
                     "False positive rate": flag[neg].mean(), "ROC-AUC": roc_auc_score(y[m], e1[m]),
                     "Mean risk, SMOTE": e1[m].mean(), "Mean risk, no SMOTE": e0[m].mean(),
                     "Reliable (100+ readmissions)": pos.sum() >= MIN_EVENTS})
fair = pd.DataFrame(rows)
save_table(fair.round(4), "05_fairness_by_group.csv", index=False)
print(fair.round(3).to_string())

gaps = []
for var, a, c in [("Race", "AfricanAmerican", "Caucasian"), ("Gender", "Female", "Male"),
                  ("Age", "Under 50", "70 and over"), ("Age", "50-69", "70 and over")]:
    ga, gc = (groups[var] == a).values, (groups[var] == c).values
    for metric, cls in [("Recall", 1), ("False positive rate", 0)]:
        rng = np.random.default_rng(SEED)
        fa, fc = flag[ga & (y == cls)], flag[gc & (y == cls)]
        d = [rng.choice(fa, len(fa)).mean() - rng.choice(fc, len(fc)).mean() for _ in range(2000)]
        gaps.append({"Comparison": f"{a} minus {c}", "Metric": metric, "Difference": fa.mean() - fc.mean(),
                     "CI low": np.percentile(d, 2.5), "CI high": np.percentile(d, 97.5)})
save_table(pd.DataFrame(gaps).round(4), "05_fairness_gaps.csv", index=False)
print(pd.DataFrame(gaps).round(3).to_string())

r = fair[fair["Reliable (100+ readmissions)"]].iloc[::-1]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.errorbar(r.Recall, r.Variable + ": " + r.Group, fmt="o", color=BLUE, capsize=3,
            xerr=[r.Recall - r["Recall CI low"], r["Recall CI high"] - r.Recall])
ax.axvline(flag[y == 1].mean(), ls="--", color=GREY, lw=1)
ax.set(xlabel="Recall with 95% CI (dashed line = all patients)", xlim=(0, 1))
save_figure("05_recall_by_group.png")
