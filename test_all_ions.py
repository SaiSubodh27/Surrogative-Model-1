#!/usr/bin/env python3
import os
import json
import subprocess
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from pymatgen.core import Structure
from extract_v8_features import _bond_geometry_stats, _wyckoff_stats, _li_dimensionality

def run_v5_v6_pipeline(cif_path):
    cmd = [
        r".\.venv\Scripts\python.exe", 
        r"Ionic_Conductivity_Predictor\predict_ionic_conductivity.py",
        "--cif", cif_path,
        "--out", "temp_out"
    ]
    # We suppress output and just read the JSON
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    stem = Path(cif_path).stem
    json_path = Path(f"temp_out/{stem}_details.json")
    if not json_path.exists():
        # Fallback to default output dir
        json_path = Path(f"Ionic_Conductivity_Predictor/prediction_details/{stem}_details.json")
        if not json_path.exists():
            return None, None
            
    with open(json_path, 'r') as f:
        d = json.load(f)
        
    try:
        base_log = d['conductivity']['base_log10_conductivity']
        corr_log = d['conductivity']['corrected']['corrected_log10_conductivity']
        return base_log, corr_log
    except Exception:
        return None, None

def run_v8_pipeline(cif_path, v8_pipeline, v8_features):
    struct = Structure.from_file(cif_path)
    out = {'ID': Path(cif_path).stem}
    out.update(_bond_geometry_stats(struct))
    out.update(_wyckoff_stats(struct))
    out.update(_li_dimensionality(struct))
    
    out['density'] = struct.density
    out['volume'] = struct.volume
    out['n_atoms'] = len(struct)
    out['volume_per_atom'] = struct.volume / len(struct)
    out['cif_lat_vol'] = struct.lattice.volume
    out['comp_li_fraction'] = struct.composition.get_atomic_fraction('Li')
    
    df = pd.DataFrame([out])
    for col in v8_features:
        if col not in df.columns:
            df[col] = np.nan
            
    X = df[v8_features]
    pred_ea = v8_pipeline.predict(X)[0]
    
    T = 300.0
    sigma0 = 1e7
    KB = 8.617333262145e-5
    LN10 = np.log(10.0)
    pred_log_cond = np.log10(sigma0 / T) - pred_ea / (KB * T * LN10)
    
    return pred_log_cond

def main():
    materials = [
        {"name": "LGPS (Lithium in Sulphide)", "file": r"Ionic_Conductivity_Predictor\demo_datasets\batch_cifs\LGPS_demo.cif", "true": -2.0},
        {"name": "Ceria (Oxygen in Oxide)", "file": r"1541472.cif", "true": -13.0},
        {"name": "BZY (Proton in Perovskite)", "file": r"BZY_Proton.cif", "true": -12.0},
        {"name": "NaSICON (Sodium in Phosphate)", "file": r"NaSICON_Sodium.cif", "true": -4.0}
    ]
    
    # Load V8 models once
    v8_pipeline = joblib.load('final_models/v8_models/v8_ea_model.pkl')
    with open('final_models/v8_models/v8_features.json', 'r') as f:
        v8_features = json.load(f)
        
    print("=========================================================================================")
    print(f"{'Material (Mobile Ion)':<32} | {'True Log(S/cm)':<15} | {'V5 (Base)':<10} | {'V6 (Corr)':<10} | {'V8 (Phys)':<10}")
    print("=========================================================================================")
    
    for mat in materials:
        if not os.path.exists(mat['file']):
            print(f"Missing {mat['file']}")
            continue
            
        base_log, corr_log = run_v5_v6_pipeline(mat['file'])
        v8_log = run_v8_pipeline(mat['file'], v8_pipeline, v8_features)
        
        base_str = f"{base_log:.2f}" if base_log is not None else "N/A"
        corr_str = f"{corr_log:.2f}" if corr_log is not None else "N/A"
        v8_str = f"{v8_log:.2f}" if v8_log is not None else "N/A"
        
        print(f"{mat['name']:<32} | {mat['true']:<15.1f} | {base_str:<10} | {corr_str:<10} | {v8_str:<10}")

if __name__ == "__main__":
    main()
