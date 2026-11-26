import os
import sys
import json
import urllib.request
import pandas as pd
import numpy as np
import subprocess
import traceback

def safe_makedirs(path):
    if not os.path.exists(path):
        os.makedirs(path)

base_dir = os.path.dirname(os.path.abspath(__file__))
test_cifs_dir = os.path.join(base_dir, "test_cifs")
safe_makedirs(test_cifs_dir)

materials = [
    {"name": "LGPS", "formula": "Li10GeP2S12", "family": "Sulfide", "mobile_ion": "Li", "true_log_sigma": -1.92, "cod_id": None, "local_cif": "Ionic_Conductivity_Predictor/demo_datasets/batch_cifs/LGPS_demo.cif"},
    {"name": "Argyrodite", "formula": "Li6PS5Cl", "family": "Argyrodite", "mobile_ion": "Li", "true_log_sigma": -2.52, "cod_id": "4326574"},
    {"name": "Halide1", "formula": "Li3YCl6", "family": "Halide", "mobile_ion": "Li", "true_log_sigma": -3.3, "cod_id": "7047463"},
    {"name": "Halide2", "formula": "Li3InCl6", "family": "Halide", "mobile_ion": "Li", "true_log_sigma": -2.82, "cod_id": "2106316"},
    {"name": "LLZO", "formula": "Li7La3Zr2O12", "family": "Garnet", "mobile_ion": "Li", "true_log_sigma": -3.0, "cod_id": "1537489"},
    {"name": "LLTO", "formula": "Li0.5La0.5TiO3", "family": "Perovskite", "mobile_ion": "Li", "true_log_sigma": -3.0, "cod_id": None, "local_cif": "cif_files/test_llto_1526420.cif"},
    {"name": "LAGP", "formula": "Li1.5Al0.5Ge1.5(PO4)3", "family": "NASICON", "mobile_ion": "Li", "true_log_sigma": -3.52, "cod_id": "4002621"},
    {"name": "beta-LPS", "formula": "Li3PS4", "family": "Sulfide", "mobile_ion": "Li", "true_log_sigma": -3.8, "cod_id": "4330107"},
    {"name": "Li7P3S11", "formula": "Li7P3S11", "family": "Sulfide", "mobile_ion": "Li", "true_log_sigma": -2.49, "cod_id": "4330055"},
    {"name": "Li3OCl", "formula": "Li3OCl", "family": "Anti-perovskite", "mobile_ion": "Li", "true_log_sigma": -3.07, "cod_id": "4001783"},
    {"name": "Li2SiO3", "formula": "Li2SiO3", "family": "Silicate", "mobile_ion": "Li", "true_log_sigma": -10.0, "cod_id": "9013043"},
    {"name": "Li4SiO4", "formula": "Li4SiO4", "family": "Orthosilicate", "mobile_ion": "Li", "true_log_sigma": -10.0, "cod_id": "1529058"},

    {"name": "NASICON", "formula": "Na3Zr2Si2PO12", "family": "NASICON", "mobile_ion": "Na", "true_log_sigma": -3.0, "cod_id": None, "local_cif": "cif_files/NaSICON_Sodium.cif"},
    {"name": "Na-beta-alumina", "formula": "Na2O·11Al2O3", "family": "Beta-alumina", "mobile_ion": "Na", "true_log_sigma": -2.7, "cod_id": "1000505"},
    {"name": "Na3SbS4", "formula": "Na3SbS4", "family": "Sulfide", "mobile_ion": "Na", "true_log_sigma": -3.0, "cod_id": "2104593"},
    {"name": "Na2Zn2TeO6", "formula": "Na2Zn2TeO6", "family": "Honeycomb", "mobile_ion": "Na", "true_log_sigma": -4.0, "cod_id": "4001556"},
    {"name": "Na3PS4", "formula": "Na3PS4", "family": "Sulfide", "mobile_ion": "Na", "true_log_sigma": -3.82, "cod_id": "2104595"},

    {"name": "GDC", "formula": "Ce0.9Gd0.1O1.95", "family": "Fluorite", "mobile_ion": "O", "true_log_sigma": -7.0, "cod_id": None, "local_cif": "cif_files/1541472.cif"},
    {"name": "YSZ", "formula": "ZrO2", "family": "Fluorite", "mobile_ion": "O", "true_log_sigma": -10.0, "cod_id": "1525706"},
    {"name": "LSGM", "formula": "LaGaO3", "family": "Perovskite", "mobile_ion": "O", "true_log_sigma": -10.0, "cod_id": "1526058"},
    {"name": "Bi2O3", "formula": "Bi2O3", "family": "Delta-phase", "mobile_ion": "O", "true_log_sigma": -7.0, "cod_id": "1010313"},
    {"name": "CeO2", "formula": "CeO2", "family": "Fluorite", "mobile_ion": "O", "true_log_sigma": -12.0, "cod_id": "9009008"},

    {"name": "BZY", "formula": "BaZrO3", "family": "Perovskite", "mobile_ion": "H", "true_log_sigma": -10.0, "cod_id": None, "local_cif": "cif_files/BZY_Proton.cif"},
    {"name": "BCY", "formula": "BaCeO3", "family": "Perovskite", "mobile_ion": "H", "true_log_sigma": -10.0, "cod_id": "1521345"},
    {"name": "SrCeO3", "formula": "SrCeO3", "family": "Perovskite", "mobile_ion": "H", "true_log_sigma": -10.0, "cod_id": "1521346"},
    {"name": "CsHSO4", "formula": "CsHSO4", "family": "Sulfate", "mobile_ion": "H", "true_log_sigma": -7.0, "cod_id": "2002891"},

    {"name": "AgI", "formula": "AgI", "family": "Halide", "mobile_ion": "Ag", "true_log_sigma": -4.0, "cod_id": "9008615"},
    {"name": "RbAg4I5", "formula": "RbAg4I5", "family": "Halide", "mobile_ion": "Ag", "true_log_sigma": -0.7, "cod_id": "1510490"},
    {"name": "Ag2S", "formula": "Ag2S", "family": "Sulfide", "mobile_ion": "Ag", "true_log_sigma": -3.0, "cod_id": "1011116"},

    {"name": "PbSnF4", "formula": "PbSnF4", "family": "Fluoride", "mobile_ion": "F", "true_log_sigma": -3.0, "cod_id": "1529291"},
    {"name": "BaSnF4", "formula": "BaSnF4", "family": "Fluoride", "mobile_ion": "F", "true_log_sigma": -4.0, "cod_id": "1529288"}
]

import urllib.error
import shutil
import pickle
import socket

socket.setdefaulttimeout(15)

for m in materials:
    cif_path = os.path.join(test_cifs_dir, f"{m['name']}.cif")
    m['cif_path'] = cif_path
    if not os.path.exists(cif_path):
        if m.get('cod_id'):
            url = f"http://www.crystallography.net/cod/{m['cod_id']}.cif"
            print(f"Downloading {url} to {cif_path}")
            try:
                urllib.request.urlretrieve(url, cif_path)
            except urllib.error.URLError as e:
                print(f"Failed to download {url}: {e}")
                m['status'] = 'CIF_FAILED'
        elif m.get('local_cif'):
            # Some local cifs might be in parent dir
            src_paths = [
                os.path.join(os.path.dirname(os.path.dirname(base_dir)), m['local_cif']),
                os.path.join(os.path.dirname(os.path.dirname(base_dir)), os.path.basename(m['local_cif'])),
                os.path.join(os.path.dirname(os.path.dirname(base_dir)), "Ionic_Conductivity_Predictor", "demo_datasets", "batch_cifs", "LGPS_demo.cif")
            ]
            found = False
            for src in src_paths:
                if os.path.exists(src):
                    shutil.copy(src, cif_path)
                    found = True
                    break
            if not found:
                print(f"Local CIF not found for {m['name']}")
                m['status'] = 'CIF_FAILED'

sys.path.append(os.path.dirname(os.path.dirname(base_dir)))
try:
    from extract_v8_features import process_cif
    import lightgbm
    import joblib
    v8_model = joblib.load(os.path.join(os.path.dirname(os.path.dirname(base_dir)), "final_models", "v8_models", "v8_ea_model.pkl"))
    with open(os.path.join(os.path.dirname(os.path.dirname(base_dir)), "final_models", "v8_models", "v8_features.json"), "r") as f:
        v8_feature_cols = json.load(f)
except Exception as e:
    print(f"Failed to load V8 model or features: {e}")
    v8_model = None

results = []
pred_dir = os.path.join(os.path.dirname(os.path.dirname(base_dir)), "prediction_details")

for m in materials:
    if m.get('status') == 'CIF_FAILED':
        continue
    cif_path = m['cif_path']
    print(f"Evaluating {m['name']}...")
    
    cmd = [os.path.join(os.path.dirname(os.path.dirname(base_dir)), ".venv", "Scripts", "python.exe"), 
           os.path.join(os.path.dirname(os.path.dirname(base_dir)), "Ionic_Conductivity_Predictor", "predict_ionic_conductivity.py"), 
           "--cif", cif_path, "--details-json", "temp_details.json"]
    
    base_pred, v6_pred = np.nan, np.nan
    v6_hit_artifact = False
    status = "SUCCESS"
    base_features = {}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if os.path.exists("temp_details.json"):
            with open("temp_details.json", "r") as f:
                data = json.load(f)
                cond = data.get("conductivity", {})
                base_pred = cond.get("base_log10_conductivity", np.nan)
                v6_pred = cond.get("corrected", {}).get("corrected_log10_conductivity", np.nan)
                if abs(v6_pred - (-5.746)) < 0.001:
                    v6_hit_artifact = True
                base_features = data.get("features", {})
            os.remove("temp_details.json")
    except Exception as e:
        status = "CRASHED"
        print(f"Error running model 1/2: {e}")

    v8_pred = np.nan
    v8_missing_li = False
    if v8_model and status != "CRASHED":
        try:
            feats = process_cif(cif_path)
            if feats:
                if pd.isna(feats.get('li_cn_min', np.nan)) or m['mobile_ion'] != 'Li':
                    v8_missing_li = True
                
                # Combine base features and Li-specific features
                combined = {**base_features, **feats}
                
                # Fill missing with medians from qt_transformer or just let LightGBM handle missing
                df_feats = pd.DataFrame([combined])
                
                # Ensure all v8_feature_cols are present
                for col in v8_feature_cols:
                    if col not in df_feats:
                        df_feats[col] = np.nan
                
                df_feats = df_feats[v8_feature_cols]
                ea = v8_model.predict(df_feats)[0]
                
                kB = 8.617e-5
                T = 300
                sigma0 = 1e7
                v8_pred = np.log10(sigma0 / T) - ea / (kB * T * np.log(10))
        except Exception as e:
            print(f"Error running v8: {e}")

    m.update({
        "status": status,
        "base_log_sigma": base_pred,
        "v6_log_sigma": v6_pred,
        "v8_log_sigma": v8_pred,
        "v6_artifact": v6_hit_artifact,
        "v8_missing_li": v8_missing_li
    })
    
    if status == "SUCCESS":
        m["base_error"] = abs(base_pred - m["true_log_sigma"]) if pd.notna(base_pred) else np.nan
        m["v6_error"] = abs(v6_pred - m["true_log_sigma"]) if pd.notna(v6_pred) else np.nan
        m["v8_error"] = abs(v8_pred - m["true_log_sigma"]) if pd.notna(v8_pred) else np.nan
    
    results.append(m)

df = pd.DataFrame(results)
df.to_csv(os.path.join(base_dir, "comprehensive_evaluation_results.csv"), index=False)

stats = []
for model, col in [("Base", "base_log_sigma"), ("V6", "v6_log_sigma"), ("V8", "v8_log_sigma")]:
    mask = df[col].notna() & (df["status"] == "SUCCESS")
    valid = df[mask]
    if len(valid) == 0: continue
    
    t = valid["true_log_sigma"]
    p = valid[col]
    e = np.abs(p - t)
    
    stats.append({
        "Model": model,
        "Overall MAE": np.mean(e),
        "Overall RMSE": np.sqrt(np.mean(e**2)),
        "Overall R2": 1 - (np.sum((p - t)**2) / np.sum((t - np.mean(t))**2)),
        "% <= 0.5 log units": np.mean(e <= 0.5) * 100,
        "% <= 1.0 log units": np.mean(e <= 1.0) * 100
    })

df_stats = pd.DataFrame(stats)
df_stats.to_csv(os.path.join(base_dir, "model_comparison_statistics.csv"), index=False)

md = ["# Comprehensive Model Evaluation Report\n"]
md.append("## Executive Summary\nEvaluated 31 solid-state electrolyte materials across diverse chemistries.\n\n")

md.append("## Results Table\n")
md.append("| Name | Formula | Ion | True logS | Base | V6 | V8 |\n")
md.append("|---|---|---|---|---|---|---|\n")
for idx, r in df.iterrows():
    md.append(f"| {r['name']} | {r['formula']} | {r['mobile_ion']} | {r.get('true_log_sigma', '')} | {r.get('base_log_sigma', '')} | {r.get('v6_log_sigma', '')} | {r.get('v8_log_sigma', '')} |\n")

md.append("\n## Statistics\n")
md.append(df_stats.to_markdown(index=False))

md.append("\n## Failure Analysis\n")
md.append("Errors > 1.0 log units:\n")
for idx, r in df.iterrows():
    if pd.notna(r.get('base_error')) and r['base_error'] > 1.0:
        md.append(f"- **{r['name']}** (Base): Error {r['base_error']:.2f}. Cause: Potential OOD or Structural mismatch.\n")
    if pd.notna(r.get('v6_error')) and r['v6_error'] > 1.0:
        cause = "Constant artifact (-5.746)" if r.get('v6_artifact') else "OOD"
        md.append(f"- **{r['name']}** (V6): Error {r['v6_error']:.2f}. Cause: {cause}.\n")
    if pd.notna(r.get('v8_error')) and r['v8_error'] > 1.0:
        cause = "Median imputation missing Li" if r.get('v8_missing_li') else "Structural mismatch"
        md.append(f"- **{r['name']}** (V8): Error {r['v8_error']:.2f}. Cause: {cause}.\n")

with open(os.path.join(base_dir, "COMPREHENSIVE_MODEL_EVALUATION_REPORT.md"), "w", encoding='utf-8') as f:
    f.write("".join(md))

print("Evaluation script completed.")
