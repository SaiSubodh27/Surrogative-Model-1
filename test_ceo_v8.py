#!/usr/bin/env python3
import os
import joblib
import json
import numpy as np
import pandas as pd
from pathlib import Path
from pymatgen.core import Structure
from extract_v8_features import _bond_geometry_stats, _wyckoff_stats, _li_dimensionality

def main():
    # We will search a few known paths for 1541472.cif (GDC-10)
    cif_name = "1541472.cif"
    found_path = None
    
    # Try looking in the archive or cod folders
    for root, dirs, files in os.walk(r"."):
        if 'venv' in root: continue
        for f in files:
            if cif_name in f:
                found_path = os.path.join(root, f)
                break
        if found_path: break
        
    if not found_path:
        print(f"Could not find {cif_name}")
        return
        
    print(f"Testing on CeO (Ceria) COD material: {found_path}")
    
    struct = Structure.from_file(found_path)
    out = {'ID': 'COD_1541472_CeO'}
    out.update(_bond_geometry_stats(struct))
    out.update(_wyckoff_stats(struct))
    out.update(_li_dimensionality(struct))
    
    out['density'] = struct.density
    out['volume'] = struct.volume
    out['n_atoms'] = len(struct)
    out['volume_per_atom'] = struct.volume / len(struct)
    out['cif_lat_vol'] = struct.lattice.volume
    out['comp_li_fraction'] = struct.composition.get_atomic_fraction('Li')
    
    pipeline = joblib.load('final_models/v8_models/v8_ea_model.pkl')
    with open('final_models/v8_models/v8_features.json', 'r') as f:
        v8_features = json.load(f)
        
    df = pd.DataFrame([out])
    for col in v8_features:
        if col not in df.columns:
            df[col] = np.nan
            
    X = df[v8_features]
    pred_ea = pipeline.predict(X)[0]
    
    # Convert Ea to log10_sigma at 300K
    T = 300.0
    sigma0 = 1e7
    KB = 8.617333262145e-5
    LN10 = np.log(10.0)
    
    pred_log_cond = np.log10(sigma0 / T) - pred_ea / (KB * T * LN10)
    
    print("\n--- V8 Predictions for CeO (Ceria GDC-10) ---")
    print(f"Li features extracted: {[k for k in out.keys() if 'li' in k.lower()]}")
    print(f"Predicted Ea: {pred_ea:.3f} eV")
    print(f"Predicted Log Cond (300K): {pred_log_cond:.3f} S/cm")

if __name__ == "__main__":
    main()
