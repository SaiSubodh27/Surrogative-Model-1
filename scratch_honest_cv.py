import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
import pickle

d = pd.read_csv("datasets/obliex_with_features.csv")
d.columns = [c.replace(" ", "_") for c in d.columns]

# Step 1: Duplicates: rows vs distinct formulas per family
print("=== 1. DUPLICATE CHECK: ROWS VS UNIQUE FORMULAS PER FAMILY ===")
dup_summary = d.groupby("Family")["formula"].agg(rows="count", unique="nunique")
dup_summary["duplicates"] = dup_summary["rows"] - dup_summary["unique"]
print(dup_summary.sort_values(by="rows", ascending=False).to_string())
n_total = len(d)
n_uniq = d["formula"].nunique()
print(f"\nTotal rows: {n_total}, Total unique formulas: {n_uniq}\n")

# Step 2 & 3: Honest CV with corrector features
with open("final_models/pretrained_models/v6_corrector_model.pkl", "rb") as f:
    m = pickle.load(f)
corrector_cols = m.feature_name_ if hasattr(m, "feature_name_") else m.booster_.feature_name()

matched_feats = [c for c in corrector_cols if c in d.columns]
base_features = matched_feats + ["Base_Log_Cond"]
y = d["True_Log_Cond"]

print(f"=== 2 & 3. HONEST CV EVALUATION (Features count: {len(base_features)}) ===")
for label, feats in [("with Base_Log_Cond", base_features),
                     ("without Base_Log_Cond", [c for c in base_features if c != "Base_Log_Cond"])]:
    for name, cv, g in [("grouped by formula", GroupKFold(5), d["formula"]),
                        ("leave-one-family-out", LeaveOneGroupOut(), d["Family"])]:
        reg = ExtraTreesRegressor(150, n_jobs=2, random_state=0)
        X = d[feats].fillna(d[feats].median())
        p = cross_val_predict(reg, X, y, cv=cv, groups=g)
        mae = np.abs(p - y).mean()
        r = np.corrcoef(p, y)[0, 1]
        print(f"{label:22s} {name:22s} MAE {mae:.2f}  r {r:.2f}")
