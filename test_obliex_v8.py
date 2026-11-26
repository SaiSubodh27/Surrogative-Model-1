#!/usr/bin/env python3
import os
import joblib
import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm

from pymatgen.core import Structure
from extract_v8_features import _bond_geometry_stats, _wyckoff_stats, _li_dimensionality

def process_obliex_cif(row):
    cif_id = str(row['ID'])
    cif_path = Path(r"Ionic_Conductivity_Pipeline\data\cifs") / f"{cif_id}.cif"
    if not cif_path.exists():
        # fallback
        cif_path = Path(r"_Archive_Old_Files\Obliex_extracted\all_randomized_cifs") / f"{cif_id}.cif"
    
    out = {'ID': cif_id}
    if not cif_path.exists():
        out['error'] = 'CIF not found'
        return out
        
    try:
        struct = Structure.from_file(cif_path)
        out.update(_bond_geometry_stats(struct))
        out.update(_wyckoff_stats(struct))
        out.update(_li_dimensionality(struct))
        
        # Add basic structure features
        out['density'] = struct.density
        out['volume'] = struct.volume
        out['n_atoms'] = len(struct)
        out['volume_per_atom'] = struct.volume / len(struct)
        out['cif_lat_vol'] = struct.lattice.volume
        
        # We don't have Magpie features here, so let's load them from obliex_with_features.csv if they exist
    except Exception as e:
        out['error'] = str(e)
    return out

def main():
    print("Loading OBLiEx dataset...")
    df = pd.read_csv('datasets/obliex_audit_ready.csv')
    
    print("Loading V8 model...")
    pipeline = joblib.load('final_models/v8_models/v8_ea_model.pkl')
    with open('final_models/v8_models/v8_features.json', 'r') as f:
        v8_features = json.load(f)
        
    print(f"Model expects {len(v8_features)} features.")
    
    # We also need the magpie features for OBLiEx. They are in 'datasets/obliex_with_features.csv'
    if os.path.exists('datasets/obliex_with_features.csv'):
        df_magpie = pd.read_csv('datasets/obliex_with_features.csv')
        # Rename ID if needed or merge
        if 'ID' in df_magpie.columns:
            df = df.merge(df_magpie, on='ID', suffixes=('', '_drop'))
            df = df[[c for c in df.columns if not c.endswith('_drop')]]
    else:
        print("WARNING: obliex_with_features.csv not found. Magpie features will be missing/imputed.")
    
    print("Extracting V8 structural features for OBLiEx...")
    rows = [row for _, row in df.iterrows()]
    with Pool(os.cpu_count()) as p:
        results = list(tqdm(p.imap(process_obliex_cif, rows), total=len(rows)))
        
    feats_df = pd.DataFrame(results)
    if 'error' in feats_df.columns:
        print(f"Failed CIF extractions: {feats_df['error'].notna().sum()}")
        feats_df = feats_df.drop(columns=['error'])
        
    # Merge
    full_df = df.merge(feats_df, on='ID', how='left')
    
    # Make sure all required features exist, if not fill with np.nan so imputer handles it
    for col in v8_features:
        if col not in full_df.columns:
            full_df[col] = np.nan
            
    X_obliex = full_df[v8_features]
    
    # Predict Ea
    print("Predicting Ea...")
    pred_ea = pipeline.predict(X_obliex)
    full_df['v8_Pred_Ea'] = pred_ea
    
    # Convert Ea to log10_sigma at 300K
    # log10(sigma) = log10(sigma0 / T) - Ea / (k_B * T * ln10)
    T = 300.0
    sigma0 = 1e7
    KB = 8.617333262145e-5
    LN10 = np.log(10.0)
    
    log_sigma0_T = np.log10(sigma0 / T)
    pred_log_cond = log_sigma0_T - pred_ea / (KB * T * LN10)
    
    full_df['v8_Pred_Log_Cond'] = pred_log_cond
    
    # Compare with True_Log_Cond
    true_log_cond = full_df['True_Log_Cond']
    
    # Drop rows where true is missing
    mask = true_log_cond.notna() & full_df['v8_Pred_Log_Cond'].notna()
    y_true = true_log_cond[mask]
    y_pred = full_df.loc[mask, 'v8_Pred_Log_Cond']
    
    mae = np.mean(np.abs(y_true - y_pred))
    r2 = np.corrcoef(y_true, y_pred)[0, 1] ** 2 if len(y_true) > 1 else np.nan
    
    print("\n" + "="*40)
    print("V8 MODEL PERFORMANCE ON OBLIEX (Unseen)")
    print("="*40)
    print(f"Number of materials : {len(y_true)}")
    print(f"MAE (log10 S/cm)    : {mae:.3f}")
    print(f"Pearson R^2         : {r2:.3f}")
    print("="*40)
    
    # Let's also check the LOFO-like performance on non-overlapping families
    # The training dataset has specific formulas.
    print("Checking on non-overlapping OBLiEx formulas...")
    if os.path.exists('datasets/ext_non_overlap.csv'):
        non_overlap_df = pd.read_csv('datasets/ext_non_overlap.csv')
        non_overlap_ids = set(non_overlap_df['ID'])
        mask_non = mask & full_df['ID'].isin(non_overlap_ids)
        if mask_non.sum() > 0:
            y_true_non = true_log_cond[mask_non]
            y_pred_non = full_df.loc[mask_non, 'v8_Pred_Log_Cond']
            mae_non = np.mean(np.abs(y_true_non - y_pred_non))
            print(f"Non-overlap N       : {len(y_true_non)}")
            print(f"Non-overlap MAE     : {mae_non:.3f}")
            
    full_df.to_csv('datasets/obliex_v8_predictions.csv', index=False)
    print("Saved predictions to datasets/obliex_v8_predictions.csv")

if __name__ == "__main__":
    main()
