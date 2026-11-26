#!/usr/bin/env python3
"""
Upgraded Physical Nernst-Einstein Hybrid Architecture (PIML v3)
==============================================================
Implementation of the upgraded physics backbone:
  log10 σ = log10[ n q² / (kB T) ]        # carrier term
          + log10[ a² ν0 / 6 ]            # jump term with mass scaling & jump distance
          + log10[ 4 θ (1 − θ) ]          # site-blocking term
          + c_ion                         # absorbs Haven ratio + ΔS/k (c_Li, c_Na)
          − β · Ea / (kB T ln10)          # Arrhenius term

Where:
  θ  = x_mobile / (κ · x_anion)           # site-occupancy proxy, κ ≈ 2
  a  = (θ / n)^(1/3)                      # mean jump distance (cm)
  ν0 = ν_ref · sqrt(m_Li / m_mobile)      # mass-scaled attempt frequency

Approach: Hybrid, not post-hoc.
  1. Optimize the 5 global physical parameters p = [κ, lg_nu, c_Li, c_Na, β] on the training fold.
  2. Fit LightGBM strictly on the RESIDUAL using init_score = phys(p, d_tr).
  3. Predict on test fold: y_hat = phys(p, d_te) + gbm.predict(X_te).

Evaluated across both:
  - 10-Fold Random CV (matching v2)
  - 10-Fold Grouped CV (grouped by host chemical system)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from scipy.optimize import least_squares
import lightgbm as lgb
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error

# Fundamental Physical Constants
kB_J = 1.380649e-23       # J/K
q_C = 1.602176634e-19     # C
T_K = 298.15              # K (25 °C room temperature)
kB_eV = 8.617333262145e-5 # eV/K
NA = 6.02214076e23        # 1/mol

DENSITY_ESTIMATES = {
    'Sulfide': 2.15,
    'Halide': 3.50,
    'Oxide': 4.85,
    'Oxysulfide': 3.20,
    'Other': 3.10
}

def phys(p, d):
    kappa, lg_nu, c_li, c_na, beta = p
    th = np.clip(d['x_mob'] / (kappa * d['x_anion']), 0.02, 0.98)
    a2 = (th / d['n_cm3']) ** (2/3)                       # cm^2
    nu = (10.0**lg_nu) * np.sqrt(6.94 / d['m_mob'])
    carrier = np.log10(d['n_cm3'] * (q_C**2) / (kB_J * T_K))
    jump = np.log10(np.maximum(a2 * nu / 6.0, 1e-25))
    block = np.log10(np.maximum(4.0 * th * (1.0 - th), 1e-10))
    c = np.where(d['is_na'] == 1, c_na, c_li)
    arr = -beta * d['Ea_hat'] / (kB_eV * T_K * np.log(10.0))
    return carrier + jump + block + c + arr

lo, hi = [1.0, 11.5, -2.0, -2.0, 0.7], [4.0, 13.5, 1.0, 1.0, 1.3]

def get_base_chem_system(formula: str) -> str:
    c = Composition(formula)
    host_els = sorted([e.symbol for e in c.elements if e.symbol not in ['Li', 'Na']])
    return '-'.join(host_els)

def build_physics_dataframe(df):
    records = []
    for idx, row in df.iterrows():
        f = row['material_formula']
        c = Composition(f)
        n_atoms = sum(c.values())
        
        li_cnt = c.get('Li', 0.0)
        na_cnt = c.get('Na', 0.0)
        is_na = 1.0 if na_cnt > li_cnt else 0.0
        m_mob = 22.98977 if is_na == 1.0 else 6.941
        
        # Site counts
        x_mob = (li_cnt + na_cnt) / n_atoms
        
        anion_list = [e for e in c.elements if e.symbol not in ['Li', 'Na', 'K', 'Rb', 'Cs', 'Mg', 'Ca', 'Sr', 'Ba']]
        anion_atoms = sum(c.get(e.symbol, 0.0) for e in anion_list)
        x_anion = max(anion_atoms / n_atoms, 0.01)
        
        # Family & Density
        el_syms = set(e.symbol for e in c.elements)
        if 'S' in el_syms and 'O' not in el_syms:
            fam = 'Sulfide'
        elif any(x in el_syms for x in ['Cl', 'Br', 'I', 'F']) and 'O' not in el_syms and 'S' not in el_syms:
            fam = 'Halide'
        elif 'O' in el_syms and 'S' not in el_syms:
            fam = 'Oxide'
        elif 'O' in el_syms and 'S' in el_syms:
            fam = 'Oxysulfide'
        else:
            fam = 'Other'
            
        rho = DENSITY_ESTIMATES.get(fam, 3.5)
        M = c.weight
        n_cm3 = (rho * NA * max(li_cnt + na_cnt, 0.01)) / M
        
        records.append({
            'x_mob': x_mob,
            'x_anion': x_anion,
            'n_cm3': n_cm3,
            'm_mob': m_mob,
            'is_na': is_na,
            'Ea_hat': row['Predicted_Ea_eV'],  # Out-of-fold Ea from v2 cross-validation
            'group': get_base_chem_system(f)
        })
    return pd.DataFrame(records)

def evaluate_predictions(y_true, y_pred, name="Model"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    r2 = r2_score(y_true, y_pred)
    diff = np.abs(y_true - y_pred)
    w05 = np.mean(diff <= 0.5) * 100
    w10 = np.mean(diff <= 1.0) * 100
    w20 = np.mean(diff <= 2.0) * 100
    print(f"{name:32s}: MAE = {mae:.3f} | RMSE = {rmse:.3f} | R2 = {r2:+.3f} | <=0.5: {w05:.1f}% | <=1.0: {w10:.1f}% | <=2.0: {w20:.1f}%")
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'w05': w05, 'w10': w10, 'w20': w20}

def main():
    df_v2 = pd.read_csv('benchmark_and_limitations_results/zip_eval/piml_v2_results.csv')
    bundle = joblib.load('final_models/piml_v2_ensemble_bundle.pkl')
    feature_names = bundle['feature_names']
    
    print(f"Loaded {len(df_v2)} materials.")
    d_phys = build_physics_dataframe(df_v2)
    y_true = df_v2['log_new_value'].values
    
    # We load the 149 features X matrix saved during v2 run or extract it
    # We can reconstruct X using feature_names
    from matminer.featurizers.composition import ElementProperty
    ep = ElementProperty.from_preset(preset_name='magpie')
    df_v2['comp_obj'] = df_v2['material_formula'].apply(Composition)
    
    # Check if pre-cached features exist
    feat_cache = 'benchmark_and_limitations_results/zip_eval/piml_v2_features_cache.parquet'
    if os.path.exists(feat_cache):
        X_df = pd.read_parquet(feat_cache)
    else:
        from train_piml_v2_ultimate import extract_domain_features, DOMAIN_FEATURE_NAMES
        df_magpie = ep.featurize_dataframe(df_v2[['comp_obj']], 'comp_obj', ignore_errors=True).drop(columns=['comp_obj'])
        domain_feats = [extract_domain_features(f) for f in df_v2['material_formula']]
        df_domain = pd.DataFrame(domain_feats, columns=DOMAIN_FEATURE_NAMES)
        X_df = pd.concat([df_domain, df_magpie], axis=1).fillna(0)
        X_df.to_parquet(feat_cache)
        
    X = X_df[feature_names].values
    print(f"Feature matrix shape: {X.shape}")
    
    # =========================================================================
    # PART 1: EVALUATION UNDER 10-FOLD RANDOM CV (Matching v2 exactly)
    # =========================================================================
    print("\n" + "="*70)
    print("      PART 1: 10-FOLD RANDOM CV (Direct comparison with v2)")
    print("="*70)
    
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    y_pred_phys_only = np.zeros(len(df_v2))
    y_pred_hybrid = np.zeros(len(df_v2))
    fitted_params_list = []
    
    for fold, (tr_idx, te_idx) in enumerate(kf.split(X)):
        d_tr, d_te = d_phys.iloc[tr_idx], d_phys.iloc[te_idx]
        y_tr, y_te = y_true[tr_idx], y_true[te_idx]
        X_tr, X_te = X[tr_idx], X[te_idx]
        
        # 1. Fit physics parameters p
        res = least_squares(lambda p: phys(p, d_tr) - y_tr, [2.0, 13.0, -0.5, -0.5, 1.0], bounds=(lo, hi))
        p = res.x
        fitted_params_list.append(p)
        
        # Pure physics prediction on test fold
        y_pred_phys_only[te_idx] = phys(p, d_te)
        
        # 2. Fit LightGBM strictly on residual using init_score = phys(p, d_tr)
        gbm = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, random_state=42, verbose=-1)
        gbm.fit(X_tr, y_tr, init_score=phys(p, d_tr))
        
        # 3. Test fold hybrid prediction
        y_pred_hybrid[te_idx] = phys(p, d_te) + gbm.predict(X_te)
        
    avg_p_random = np.mean(fitted_params_list, axis=0)
    print("Fitted physics parameters p (mean across folds):")
    print(f"  kappa (site ratio)     = {avg_p_random[0]:.3f}  (target ~ 2.0)")
    print(f"  lg(nu_ref) (phonon)    = {avg_p_random[1]:.3f}  (10^{avg_p_random[1]:.2f} Hz)")
    print(f"  c_Li (Haven/entropy)   = {avg_p_random[2]:.3f}")
    print(f"  c_Na (Haven/entropy)   = {avg_p_random[3]:.3f}")
    print(f"  beta (Arrhenius scale) = {avg_p_random[4]:.3f}  (target ~ 1.0)")
    
    print("\n--- Model Comparison on 10-Fold Random CV ---")
    evaluate_predictions(y_true, df_v2['PIML_v2_Log_Sigma'].values, "PIML v2 (Previous Stacked Ensemble)")
    evaluate_predictions(y_true, y_pred_phys_only, "New Upgraded Physics Alone (No ML)")
    evaluate_predictions(y_true, y_pred_hybrid, "New Physics + LightGBM Hybrid")
    
    # =========================================================================
    # PART 2: EVALUATION UNDER 10-FOLD GROUPED CV (Grouped by Chemical System)
    # =========================================================================
    print("\n" + "="*70)
    print("      PART 2: 10-FOLD GROUPED CV (Grouped by Host Chemical System)")
    print("="*70)
    
    groups = d_phys['group'].values
    gkf = GroupKFold(n_splits=10)
    
    y_pred_v2_grouped = np.zeros(len(df_v2))
    y_pred_hybrid_grouped = np.zeros(len(df_v2))
    fitted_params_grouped = []
    
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, y_true, groups)):
        d_tr, d_te = d_phys.iloc[tr_idx], d_phys.iloc[te_idx]
        y_tr, y_te = y_true[tr_idx], y_true[te_idx]
        X_tr, X_te = X[tr_idx], X[te_idx]
        
        # Fit baseline LightGBM alone on grouped CV
        base_gbm = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, random_state=42, verbose=-1)
        base_gbm.fit(X_tr, y_tr)
        y_pred_v2_grouped[te_idx] = base_gbm.predict(X_te)
        
        # Fit physics + residual LightGBM
        res = least_squares(lambda p: phys(p, d_tr) - y_tr, [2.0, 13.0, -0.5, -0.5, 1.0], bounds=(lo, hi))
        p = res.x
        fitted_params_grouped.append(p)
        
        hybrid_gbm = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, random_state=42, verbose=-1)
        hybrid_gbm.fit(X_tr, y_tr, init_score=phys(p, d_tr))
        y_pred_hybrid_grouped[te_idx] = phys(p, d_te) + hybrid_gbm.predict(X_te)
        
    avg_p_grouped = np.mean(fitted_params_grouped, axis=0)
    print("Fitted physics parameters p (Grouped CV mean):")
    print(f"  kappa = {avg_p_grouped[0]:.3f} | lg(nu_ref) = {avg_p_grouped[1]:.3f} | c_Li = {avg_p_grouped[2]:.3f} | c_Na = {avg_p_grouped[3]:.3f} | beta = {avg_p_grouped[4]:.3f}")
    
    print("\n--- Model Comparison on 10-Fold Grouped CV ---")
    evaluate_predictions(y_true, y_pred_v2_grouped, "Standard ML Alone (Grouped CV)")
    evaluate_predictions(y_true, y_pred_hybrid_grouped, "New Physics + LightGBM Hybrid (Grouped CV)")
    
    # Save results
    df_v2['Physics_Backbone_Log_Sigma'] = y_pred_phys_only
    df_v2['PIML_v3_Hybrid_Log_Sigma'] = y_pred_hybrid
    df_v2['PIML_v3_Hybrid_Sigma_S_cm'] = 10.0 ** y_pred_hybrid
    df_v2['Grouped_CV_Hybrid_Log_Sigma'] = y_pred_hybrid_grouped
    
    out_path = 'benchmark_and_limitations_results/zip_eval/piml_v3_hybrid_results.csv'
    df_v2.to_csv(out_path, index=False)
    print(f"\nSaved complete results to {out_path}")

if __name__ == '__main__':
    main()
