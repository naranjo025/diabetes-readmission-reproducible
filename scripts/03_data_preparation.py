"""CRISP-DM Phase 3: Data Preparation. Applies the exclusions in a fixed order and splits the data."""
import pandas as pd
from sklearn.model_selection import train_test_split
from common import EXPIRED, HOSPICE, PROCESSED, RAW, SEED, read, save_table

df = read(RAW / "diabetic_data.csv")
flow = [("Raw hospital stays", len(df))]
# The order matters: choosing the first stay BEFORE these exclusions gives a different sample.
df = df[df.gender != "Unknown/Invalid"]
flow.append(("After removing unknown gender", len(df)))
df = df[~df.discharge_disposition_id.isin(EXPIRED + HOSPICE)]
flow.append(("After removing death and hospice discharges", len(df)))
df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
flow.append(("After keeping each patient's first remaining stay", len(df)))

df["target"] = (df.readmitted == "<30").astype(int)
df = df.drop(columns=["encounter_id", "patient_nbr", "readmitted"])
train, temp = train_test_split(df, test_size=0.4, stratify=df.target, random_state=SEED)
val, test = train_test_split(temp, test_size=0.5, stratify=temp.target, random_state=SEED)
for name, part in [("train", train), ("validation", val), ("test", test)]:
    part.to_csv(PROCESSED / f"{name}.csv", index=False, na_rep="?", lineterminator="\n")
    flow.append((f"{name.capitalize()} set", len(part)))
    print(f"{name:>10}: {len(part):>6} patients, {part.target.mean():.2%} readmitted")
save_table(pd.DataFrame(flow, columns=["Step", "Rows"]), "03_sample_flow.csv", index=False)
