#!/usr/bin/env python3
import os
import joblib
import json
import numpy as np
import pandas as pd
from pathlib import Path
from pymatgen.core import Structure
from extract_v8_features import _bond_geometry_stats, _wyckoff_stats, _li_dimensionality

def test_unseen_material(cif_path, material_name, true_ea_range):
    if not os.path.exists(cif_path):
        print(f"File not found: {cif_path}")
        return
        
    struct = Structure.from_file(cif_path)
    out = {'ID': material_name}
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
    
    print(f"\n--- Results for {material_name} ---")
    print(f"Predicted Ea:      {pred_ea:.3f} eV")
    print(f"True Experimental: {true_ea_range}")
    
    # Also print the main physical feature it extracted:
    cn_min = out.get('li_cn_min', 'NaN')
    dim_3d = out.get('li_dim_3d', 'NaN')
    print(f"-> Physical features extracted: Li bottleneck (cn_min) = {cn_min}, 3D Network = {dim_3d}")

def main():
    materials = [
        (r"Ionic_Conductivity_Predictor\demo_datasets\batch_cifs\LGPS_demo.cif", "LGPS (Sulfide Solid Electrolyte)", "0.22 - 0.25 eV"),
        (r"test_llto_1526420.cif", "LLTO (Perovskite Solid Electrolyte)", "0.26 - 0.30 eV")
    ]
    
    for path, name, true_ea in materials:
        test_unseen_material(path, name, true_ea)

if __name__ == "__main__":
    main()
