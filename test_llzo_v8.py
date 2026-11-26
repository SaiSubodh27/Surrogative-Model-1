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
    cif_path = r"Ionic_Conductivity_Predictor\demo_datasets\cifs\LLZO_cubic_demo.cif"
    if not os.path.exists(cif_path):
        print("CIF not found")
        return
        
    print(f"Testing on external data: {cif_path}")
    
    # Extract features
    struct = Structure.from_file(cif_path)
    out = {'ID': 'LLZO_cubic'}
    out.update(_bond_geometry_stats(struct))
    out.update(_wyckoff_stats(struct))
    out.update(_li_dimensionality(struct))
    out['density'] = struct.density
    out['volume'] = struct.volume
    out['n_atoms'] = len(struct)
    out['volume_per_atom'] = struct.volume / len(struct)
    out['cif_lat_vol'] = struct.lattice.volume
    out['comp_li_fraction'] = struct.composition.get_atomic_fraction('Li')
    
    # Load V8 model
    pipeline = joblib.load('final_models/v8_models/v8_ea_model.pkl')
    with open('final_models/v8_models/v8_features.json', 'r') as f:
        v8_features = json.load(f)
        
    # Create DF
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
    
    print(f"\n--- V8 Predictions for LLZO ---")
    print(f"Predicted Ea: {pred_ea:.3f} eV")
    print(f"Predicted Log Cond (300K): {pred_log_cond:.3f} S/cm")
    print(f"Experimental Log Cond: ~ -3.5 to -4.0 S/cm")
    print(f"Experimental Ea: ~ 0.30 - 0.35 eV")
    
if __name__ == "__main__":
    main()
