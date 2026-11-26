import pandas as pd
import numpy as np

df = pd.read_csv("benchmark_and_limitations_results/zip_eval/materialformula_LiNa_afterSD.csv")
print(f"Total rows in raw CSV: {len(df)}")

# Check rows 36-40
print("\n--- Rows 36 to 40 (0-indexed) ---")
for i in range(36, min(41, len(df))):
    print(f"Index {i} (CSV Line {i+2}): {df.iloc[i]['material_formula']} | log_sigma = {df.iloc[i]['log_new_value']}")

# Entries with sigma > 0.1 S/cm (log10 > -1.0)
high_sigma = df[df["log_new_value"] > -1.0]
print(f"\n--- Entries with log_new_value > -1.0 (sigma > 0.1 S/cm): {len(high_sigma)} ---")
for idx, r in high_sigma.iterrows():
    sig = 10.0 ** r['log_new_value']
    print(f"Index {idx} (Line {idx+2}): {r['material_formula']} | log = {r['log_new_value']:.4f} | sigma = {sig:.4f} S/cm")

# Check Li vs Na counts
is_na = df["material_formula"].apply(lambda f: "Na" in f and "Li" not in f)
is_li = df["material_formula"].apply(lambda f: "Li" in f and "Na" not in f)
is_both = df["material_formula"].apply(lambda f: "Li" in f and "Na" in f)
is_neither = df["material_formula"].apply(lambda f: "Li" not in f and "Na" not in f)

print(f"\n--- Ion Classification of 971 materials ---")
print(f"Pure Li-containing: {is_li.sum()}")
print(f"Pure Na-containing: {is_na.sum()}")
print(f"Mixed Li + Na:      {is_both.sum()}")
print(f"Neither Li nor Na:  {is_neither.sum()}")
print(f"Total:              {len(df)}")

# Duplicate formulas
dup_formulas = df[df.duplicated(subset=["material_formula"], keep=False)].sort_values("material_formula")
print(f"\n--- Duplicate Formulas ---")
print(f"Total duplicate rows: {len(dup_formulas)}")
print(f"Unique formulas duplicated: {dup_formulas['material_formula'].nunique()}")
if len(dup_formulas) > 0:
    for f, group in dup_formulas.groupby('material_formula'):
        logs = group['log_new_value'].tolist()
        indices = group.index.tolist()
        print(f"Formula: {f} | Counts: {len(group)} | Indices: {indices} | log_values: {[round(x, 4) for x in logs]}")
