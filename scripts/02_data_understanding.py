"""CRISP-DM Phase 2: Data Understanding. Describes the raw data and its anomalies."""
import pandas as pd
import matplotlib.pyplot as plt
from common import BLUE, EXPIRED, HOSPICE, ORANGE, RAW, read, save_figure, save_table

raw = read(RAW / "diabetic_data.csv")
y = raw.readmitted == "<30"

save_table(pd.DataFrame({
    "Value": {"Hospital stays": len(raw), "Columns": raw.shape[1],
              "Unique patients": raw.patient_nbr.nunique(),
              "Patients with more than one stay": int((raw.patient_nbr.value_counts() > 1).sum()),
              "Readmitted within 30 days": int(y.sum()),
              "Stays ending in death": int(raw.discharge_disposition_id.isin(EXPIRED).sum()),
              "Stays discharged to hospice": int(raw.discharge_disposition_id.isin(HOSPICE).sum()),
              "Unknown gender": int((raw.gender == "Unknown/Invalid").sum()),
              "Distinct primary diagnosis codes": raw.diag_1.nunique()}}).rename_axis("Measure"),
    "02_data_summary.csv")

miss = raw.isna().mean().mul(100)
miss = miss[miss > 0].sort_values()
save_table(miss.round(2).rename("Percent missing").rename_axis("Column"), "02_missing_values.csv")
fig, ax = plt.subplots(figsize=(6, 3))
miss.plot.barh(ax=ax, color=BLUE)
for i, v in enumerate(miss):
    ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=8)
ax.set(xlabel="Percent of records missing", ylabel="", xlim=(0, 110))
save_figure("02_missing_values.png")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
y.groupby(raw.age).mean().mul(100).plot.bar(ax=ax[0], color=BLUE)
ax[0].set(xlabel="Age group", ylabel="% readmitted within 30 days", title="By age group")
ax[0].tick_params(axis="x", rotation=45, labelsize=8)
y.groupby(raw.number_inpatient.clip(upper=5)).mean().mul(100).plot.bar(ax=ax[1], color=ORANGE)
ax[1].set(xlabel="Inpatient visits in prior year (5 = 5 or more)", title="By prior inpatient visits")
ax[1].tick_params(axis="x", rotation=0)
save_figure("02_readmission_patterns.png")
