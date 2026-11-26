#!/usr/bin/env python3
"""
Full Benchmark of Universal V8 Model across all 32 Materials.

Runs predict_universal_conductivity on all 32 materials from the comprehensive evaluation suite,
directly comparing:
  - Model 1: Base Surrogate Model
  - Model 2: V6 OBLiEx Residual Corrector
  - Model 3: Legacy V8 (Single-ion / Li-only)
  - Model 4: Universal V8 (Upgraded Multi-Ion Physics)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

WORKSPACE = Path(r"c:\Users\saisu\OneDrive\Desktop\Surroggative modesl")
sys.path.append(str(WORKSPACE))

from predict_universal_ionic_conductivity import predict_universal_conductivity

EVAL_DIR = WORKSPACE / "benchmark_and_limitations_results" / "comprehensive_evaluation"
PREV_RES_CSV = EVAL_DIR / "comprehensive_evaluation_results.csv"

if not PREV_RES_CSV.exists():
    raise FileNotFoundError(f"Previous results not found: {PREV_RES_CSV}")

df = pd.read_csv(PREV_RES_CSV)
print(f"Loaded {len(df)} materials from previous benchmark.")

# Map clean ion symbol
def get_clean_ion(raw_ion):
    mapping = {
        "Li+": "Li", "Na+": "Na", "O2-": "O", "H+": "H",
        "Ag+": "Ag", "F-": "F"
    }
    return mapping.get(raw_ion, "Li")

univ_results = []
cif_dir = EVAL_DIR / "test_cifs"

print("\n" + "=" * 90)
print(f"{'ID':7s} | {'Material':15s} | {'Ion':3s} | {'True logS':9s} | {'Base logS':9s} | {'V6 logS':8s} | {'Leg.V8':8s} | {'Univ.V8':8s} | {'Univ.Ea':8s} | {'Univ.Err':8s}")
print("=" * 90)

for idx, r in df.iterrows():
    mat_id = r["ID"]
    mat_name = r["Name"]
    raw_ion = r["Mobile_Ion"]
    clean_ion = get_clean_ion(raw_ion)
    true_log = r["True_Log_Sigma"]
    
    # Locate CIF file
    cif_name = f"{mat_name.replace(' ', '_').replace('-', '_')}.cif"
    cif_path = cif_dir / cif_name
    
    if not cif_path.exists():
        # Try finding by formula or ID
        candidates = list(cif_dir.glob(f"*{mat_name.split()[0]}*.cif"))
        if candidates:
            cif_path = candidates[0]
        else:
            print(f"[{mat_id}] CIF missing: {cif_name}")
            univ_results.append({
                "Univ_V8_Log_Sigma": np.nan, "Univ_V8_Sigma_S_cm": np.nan,
                "Univ_V8_Ea_eV": np.nan, "Univ_V8_Abs_Error": np.nan
            })
            continue

    try:
        res = predict_universal_conductivity(str(cif_path), working_ion=clean_ion, temp_k=298.15)
        u_log = res["predicted_log10_sigma"]
        u_sig = res["predicted_sigma_S_per_cm"]
        u_ea = res["predicted_ea_eV"]
        u_err = abs(u_log - true_log)
    except Exception as e:
        print(f"[{mat_id}] Error: {e}")
        u_log, u_sig, u_ea, u_err = np.nan, np.nan, np.nan, np.nan

    univ_results.append({
        "Univ_V8_Log_Sigma": u_log,
        "Univ_V8_Sigma_S_cm": u_sig,
        "Univ_V8_Ea_eV": u_ea,
        "Univ_V8_Abs_Error": round(u_err, 3) if pd.notna(u_err) else np.nan
    })

    b_log = f"{r['M1_Base_Log_Sigma']:.2f}" if pd.notna(r['M1_Base_Log_Sigma']) else "N/A"
    v6_log = f"{r['M2_v6_Log_Sigma']:.2f}" if pd.notna(r['M2_v6_Log_Sigma']) else "N/A"
    l8_log = f"{r['M3_v8_Log_Sigma']:.2f}" if pd.notna(r['M3_v8_Log_Sigma']) else "N/A"
    u_log_str = f"{u_log:.2f}" if pd.notna(u_log) else "N/A"
    u_ea_str = f"{u_ea:.2f} eV" if pd.notna(u_ea) else "N/A"
    u_err_str = f"{u_err:.2f}" if pd.notna(u_err) else "N/A"

    print(f"{mat_id:7s} | {mat_name:15s} | {clean_ion:3s} | {true_log:9.2f} | {b_log:9s} | {v6_log:8s} | {l8_log:8s} | {u_log_str:8s} | {u_ea_str:8s} | {u_err_str:8s}")

# Merge results
df_univ = pd.DataFrame(univ_results)
df_all = pd.concat([df, df_univ], axis=1)

# Save merged CSV
out_csv = EVAL_DIR / "universal_v8_evaluation_results.csv"
df_all.to_csv(out_csv, index=False)
print(f"\nSaved all results to: {out_csv}")

# Compute Statistics Comparison
def compute_met(true_s, pred_s):
    mask = true_s.notna() & pred_s.notna()
    yt = true_s[mask]
    yp = pred_s[mask]
    if len(yt) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "Pct_05": 0.0, "Pct_10": 0.0, "Count": 0}
    err = np.abs(yp - yt)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_tot = np.sum((yt - np.mean(yt))**2)
    ss_res = np.sum((yt - yp)**2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else 0.0
    return {
        "Count": len(yt),
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 3),
        "Pct_05": round(float(np.mean(err <= 0.5) * 100), 1),
        "Pct_10": round(float(np.mean(err <= 1.0) * 100), 1)
    }

models_to_eval = [
    ("Model 1: Base Surrogate", "M1_Base_Log_Sigma"),
    ("Model 2: V6 Corrector", "M2_v6_Log_Sigma"),
    ("Model 3: Legacy V8 (Li-Only)", "M3_v8_Log_Sigma"),
    ("Model 4: Universal V8 (Upgraded)", "Univ_V8_Log_Sigma")
]

stat_list = []
# Overall
for m_name, col in models_to_eval:
    met = compute_met(df_all["True_Log_Sigma"], df_all[col])
    stat_list.append({"Category": "OVERALL", "Group": "All 32 Materials", "Model": m_name, **met})

# By Mobile Ion
for raw_ion in sorted(df_all["Mobile_Ion"].unique()):
    sub = df_all[df_all["Mobile_Ion"] == raw_ion]
    for m_name, col in models_to_eval:
        met = compute_met(sub["True_Log_Sigma"], sub[col])
        stat_list.append({"Category": "Mobile Ion", "Group": raw_ion, "Model": m_name, **met})

df_stat = pd.DataFrame(stat_list)
stat_csv = EVAL_DIR / "universal_v8_model_statistics.csv"
df_stat.to_csv(stat_csv, index=False)

print("\n" + "=" * 90)
print("--- OVERALL FOUR-MODEL STATISTICAL COMPARISON ---")
print("=" * 90)
ov = df_stat[df_stat["Category"] == "OVERALL"][["Model", "Count", "MAE", "RMSE", "R2", "Pct_05", "Pct_10"]]
print(ov.to_string(index=False))

print("\n" + "=" * 90)
print("--- MAE BREAKDOWN BY MOBILE ION TYPE ---")
print("=" * 90)
piv = df_stat[df_stat["Category"] == "Mobile Ion"].pivot(index="Group", columns="Model", values="MAE")
print(piv.to_string())

# Generate Markdown Report
md_lines = []
md_lines.append("# Universal V8 Upgrade: 32-Material Validation Report\n\n")
md_lines.append("## 1. Overall Performance Comparison\n\n")
md_lines.append("| Model | Count | MAE (log units) | RMSE (log units) | $R^2$ Score | % within 0.5 log units | % within 1.0 log units |\n")
md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
for _, r in ov.iterrows():
    bold = "**" if "Universal V8" in r["Model"] else ""
    md_lines.append(f"| {bold}{r['Model']}{bold} | {r['Count']} | {bold}{r['MAE']:.3f}{bold} | {r['RMSE']:.3f} | {r['R2']:.3f} | {r['Pct_05']:.1f}% | {r['Pct_10']:.1f}% |\n")

md_lines.append("\n## 2. MAE by Mobile Ion Type (Lower is Better)\n\n")
md_lines.append("| Mobile Ion | Count | Model 1 (Base) | Model 2 (V6) | Model 3 (Legacy V8) | **Model 4 (Universal V8)** | Winner |\n")
md_lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")

for ion in sorted(df_all["Mobile_Ion"].unique()):
    sub_m = df_stat[(df_stat["Category"] == "Mobile Ion") & (df_stat["Group"] == ion)]
    m1 = sub_m[sub_m["Model"] == "Model 1: Base Surrogate"]["MAE"].values[0]
    m2 = sub_m[sub_m["Model"] == "Model 2: V6 Corrector"]["MAE"].values[0]
    m3 = sub_m[sub_m["Model"] == "Model 3: Legacy V8 (Li-Only)"]["MAE"].values[0]
    m4 = sub_m[sub_m["Model"] == "Model 4: Universal V8 (Upgraded)"]["MAE"].values[0]
    
    vals = {"Base": m1, "V6": m2, "Leg.V8": m3, "Univ.V8": m4}
    valid_vals = {k: v for k, v in vals.items() if pd.notna(v)}
    winner = min(valid_vals, key=valid_vals.get) if valid_vals else "N/A"
    cnt = sub_m["Count"].values[0]
    md_lines.append(f"| **{ion}** | {cnt} | {m1:.3f} | {m2:.3f} | {m3:.3f} | **{m4:.3f}** | **{winner}** |\n")

report_file = EVAL_DIR / "UNIVERSAL_V8_VALIDATION_REPORT.md"
with open(report_file, "w", encoding="utf-8") as f:
    f.writelines(md_lines)

print(f"\nWritten Markdown summary to: {report_file}")
