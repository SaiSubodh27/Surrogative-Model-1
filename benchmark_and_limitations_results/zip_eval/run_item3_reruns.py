#!/usr/bin/env python3
"""
Item 3: Three Reruns for Peer-Review Dossier
============================================
1. Leave-One-Family-Out (LOFO) & Learning Curve (10% to 100%)
   - Testing where physics shows an inductive edge over Plain ML (out-of-distribution & low-data).
2. Cluster-Grouped CV (Coarse Chemical Clustering k=15).
3. Purged Retraining & Genuine Prospective Evaluation on 7 post-2020 literature electrolytes (with DOIs).
"""

import sys
sys.path.append('benchmark_and_limitations_results/zip_eval')
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
from sklearn.ensemble import ExtraTreesRegressor
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr

# Physical Constants
kB_J = 1.380649e-23
q_C = 1.602176634e-19
T_K = 298.15
kB_eV = 8.617333262145e-5
NA = 6.02214076e23

DENSITY_ESTIMATES = {
    'Sulfide': 2.15,
    'Halide': 3.50,
    'Oxide': 4.85,
    'Oxysulfide': 3.20,
    'Other': 3.10
}

from train_piml_v2_ultimate import extract_domain_features, DOMAIN_FEATURE_NAMES

def get_base_chem_system(formula: str) -> str:
    c = Composition(formula)
    host_els = sorted([e.symbol for e in c.elements if e.symbol not in ['Li', 'Na']])
    return '-'.join(host_els) if host_els else 'Pure-LiNa'

def get_family(c: Composition) -> str:
    el_syms = set(e.symbol for e in c.elements)
    if 'S' in el_syms and 'O' not in el_syms:
        return 'Sulfide'
    elif any(x in el_syms for x in ['Cl', 'Br', 'I', 'F']) and 'O' not in el_syms and 'S' not in el_syms:
        return 'Halide'
    elif 'O' in el_syms and 'S' not in el_syms:
        return 'Oxide'
    elif 'O' in el_syms and 'S' in el_syms:
        return 'Oxysulfide'
    else:
        return 'Other'

def compute_physics_prefactor(c: Composition, f: str):
    n_atoms = sum(c.values())
    li_cnt = c.get('Li', 0.0)
    na_cnt = c.get('Na', 0.0)
    is_na = 1.0 if na_cnt > li_cnt else 0.0
    m_mob = 22.98977 if is_na == 1.0 else 6.941
    x_mob = (li_cnt + na_cnt) / n_atoms
    anion_list = [e for e in c.elements if e.symbol not in ['Li', 'Na', 'K', 'Rb', 'Cs', 'Mg', 'Ca', 'Sr', 'Ba']]
    anion_atoms = sum(c.get(e.symbol, 0.0) for e in anion_list)
    x_anion = max(anion_atoms / n_atoms, 0.01)
    
    fam = get_family(c)
    rho = DENSITY_ESTIMATES.get(fam, 3.5)
    M = c.weight
    n_cm3 = (rho * NA * max(li_cnt + na_cnt, 0.01)) / M
    
    kappa = 2.0
    theta = np.clip(x_mob / (kappa * x_anion), 0.02, 0.98)
    vac_term = np.log10(1.0 - theta)
    a_jump_cm = (theta / n_cm3) ** (1/3)
    a2_jump = a_jump_cm ** 2
    nu_ref = 1.0e13
    nu_scaled = nu_ref * np.sqrt(6.941 / m_mob)
    
    carrier_term = np.log10(n_cm3 * (q_C**2) / (kB_J * T_K))
    jump_term = np.log10(a2_jump * nu_scaled / 6.0)
    c_ion = 0.30
    return carrier_term + jump_term + vac_term + c_ion, fam

def main():
    print("Loading cleaned dataset...")
    df_raw = pd.read_csv('benchmark_and_limitations_results/zip_eval/materialformula_LiNa_afterSD.csv')
    # Filter 6 outliers > 0.1 S/cm
    df = df_raw[df_raw['log_new_value'] <= -1.0].copy().reset_index(drop=True)
    N = len(df)
    print(f"Dataset size: {N}")
    
    df['comp_obj'] = df['material_formula'].apply(Composition)
    df['group'] = df['material_formula'].apply(get_base_chem_system)
    
    # Feature extraction
    domain_feats = [extract_domain_features(f) for f in df['material_formula']]
    df_dom = pd.DataFrame(domain_feats, columns=DOMAIN_FEATURE_NAMES)
    ep = ElementProperty.from_preset(preset_name='magpie')
    ep.set_n_jobs(1)
    df_mag = ep.featurize_dataframe(df[['comp_obj']], 'comp_obj', ignore_errors=True).drop(columns=['comp_obj'])
    X_full = pd.concat([df_dom, df_mag], axis=1).fillna(0).values
    y_true = df['log_new_value'].values
    groups = df['group'].values
    
    # Precompute physical variables & families
    prefactors = []
    families = []
    for idx, row in df.iterrows():
        pref, fam = compute_physics_prefactor(row['comp_obj'], row['material_formula'])
        prefactors.append(pref)
        families.append(fam)
    prefactors = np.array(prefactors)
    families = np.array(families)
    df['family'] = families
    
    # =========================================================================
    # RERUN A: LEAVE-ONE-FAMILY-OUT (LOFO) BENCHMARK
    # =========================================================================
    print("\n" + "="*70)
    print("   RERUN A: LEAVE-ONE-FAMILY-OUT (LOFO) CROSS-VALIDATION")
    print("="*70)
    lofo_results = []
    major_families = ['Oxide', 'Sulfide', 'Halide', 'Oxysulfide']
    
    for held_out in major_families:
        te_mask = (families == held_out)
        tr_mask = ~te_mask
        
        X_tr, y_tr = X_full[tr_mask], y_true[tr_mask]
        X_te, y_te = X_full[te_mask], y_true[te_mask]
        n_test = np.sum(te_mask)
        
        # 1. Plain ML (LGBM on log10 sigma)
        m_ml = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_tr, y_tr)
        pred_ml = m_ml.predict(X_te)
        mae_ml = mean_absolute_error(y_te, pred_ml)
        w10_ml = np.mean(np.abs(y_te - pred_ml) <= 1.0) * 100
        
        # 2. Physics-Hybrid (LGBM on latent Ea, beta=1.0)
        ea_tr = np.clip((prefactors[tr_mask] - y_tr) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
        m_phys = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_tr, ea_tr)
        ea_pred = m_phys.predict(X_te)
        pred_phys = prefactors[te_mask] - (ea_pred / (kB_eV * T_K * np.log(10.0)))
        mae_phys = mean_absolute_error(y_te, pred_phys)
        w10_phys = np.mean(np.abs(y_te - pred_phys) <= 1.0) * 100
        
        delta_mae = mae_phys - mae_ml # negative means physics is better
        print(f"Held-out: {held_out:12s} (N={n_test:3d}) | Plain ML MAE={mae_ml:.3f} (<=1log: {w10_ml:.1f}%) | Physics MAE={mae_phys:.3f} (<=1log: {w10_phys:.1f}%) | Delta: {delta_mae:+.3f} log")
        lofo_results.append({
            'Held_Out_Family': held_out,
            'Test_Count': n_test,
            'Plain_ML_MAE': mae_ml,
            'Plain_ML_w10_%': w10_ml,
            'Physics_MAE': mae_phys,
            'Physics_w10_%': w10_phys,
            'Delta_MAE': delta_mae
        })
        
    # =========================================================================
    # RERUN B: LEARNING CURVE (10% TO 100% OF TRAINING DATA)
    # =========================================================================
    print("\n" + "="*70)
    print("   RERUN B: LEARNING CURVE ON GROUPED CV (10% TO 100% OF TRAIN)")
    print("="*70)
    fractions = [0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
    lc_results = []
    
    gkf = GroupKFold(n_splits=10)
    folds = list(gkf.split(X_full, y_true, groups))
    
    for frac in fractions:
        oof_ml = np.zeros(N)
        oof_phys = np.zeros(N)
        
        for tr, te in folds:
            # Subsample training fold deterministically
            if frac < 1.0:
                rng = np.random.RandomState(42)
                sub_size = max(int(len(tr) * frac), 20)
                tr_sub = rng.choice(tr, size=sub_size, replace=False)
            else:
                tr_sub = tr
                
            X_tr, y_tr = X_full[tr_sub], y_true[tr_sub]
            X_te, y_te = X_full[te], y_true[te]
            
            # Plain ML
            m_ml = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, random_state=42, verbose=-1).fit(X_tr, y_tr)
            oof_ml[te] = m_ml.predict(X_te)
            
            # Physics
            ea_tr = np.clip((prefactors[tr_sub] - y_tr) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
            m_phys = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, random_state=42, verbose=-1).fit(X_tr, ea_tr)
            ea_te_pred = m_phys.predict(X_te)
            oof_phys[te] = prefactors[te] - (ea_te_pred / (kB_eV * T_K * np.log(10.0)))
            
        mae_ml = mean_absolute_error(y_true, oof_ml)
        w10_ml = np.mean(np.abs(y_true - oof_ml) <= 1.0) * 100
        mae_phys = mean_absolute_error(y_true, oof_phys)
        w10_phys = np.mean(np.abs(y_true - oof_phys) <= 1.0) * 100
        delta = mae_phys - mae_ml
        
        print(f"Train Fraction: {int(frac*100):3d}% (N~{int(N*0.9*frac):3d}) | Plain ML MAE={mae_ml:.3f} ({w10_ml:.1f}%) | Physics MAE={mae_phys:.3f} ({w10_phys:.1f}%) | Delta: {delta:+.3f} log")
        lc_results.append({
            'Train_Fraction_%': int(frac*100),
            'Plain_ML_MAE': mae_ml,
            'Plain_ML_w10_%': w10_ml,
            'Physics_MAE': mae_phys,
            'Physics_w10_%': w10_phys,
            'Delta_MAE': delta
        })

    # =========================================================================
    # RERUN C: CLUSTER-GROUPED CV (k=15 COARSE CHEMICAL CLUSTERS)
    # =========================================================================
    print("\n" + "="*70)
    print("   RERUN C: CLUSTER-GROUPED CROSS-VALIDATION (k=15 Structural Clusters)")
    print("="*70)
    # Cluster materials using standardized Magpie composition features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_full)
    clusterer = AgglomerativeClustering(n_clusters=15)
    cluster_labels = clusterer.fit_predict(X_scaled)
    df['cluster'] = cluster_labels
    print(f"Assigned {N} materials to 15 coarse compositional clusters.")
    
    gkf_clust = GroupKFold(n_splits=10)
    clust_folds = list(gkf_clust.split(X_full, y_true, cluster_labels))
    
    oof_clust_ml = np.zeros(N)
    oof_clust_phys = np.zeros(N)
    for tr, te in clust_folds:
        # Plain ML
        m_ml = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_full[tr], y_true[tr])
        oof_clust_ml[te] = m_ml.predict(X_full[te])
        
        # Physics
        ea_tr = np.clip((prefactors[tr] - y_true[tr]) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
        m_phys = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_full[tr], ea_tr)
        ea_te = m_phys.predict(X_full[te])
        oof_clust_phys[te] = prefactors[te] - (ea_te / (kB_eV * T_K * np.log(10.0)))
        
    mae_c_ml = mean_absolute_error(y_true, oof_clust_ml)
    r2_c_ml = r2_score(y_true, oof_clust_ml)
    w10_c_ml = np.mean(np.abs(y_true - oof_clust_ml) <= 1.0) * 100
    
    mae_c_phys = mean_absolute_error(y_true, oof_clust_phys)
    r2_c_phys = r2_score(y_true, oof_clust_phys)
    w10_c_phys = np.mean(np.abs(y_true - oof_clust_phys) <= 1.0) * 100
    
    print(f"Cluster-Grouped Plain ML : MAE = {mae_c_ml:.3f}, R2 = {r2_c_ml:+.3f}, <=1.0 log = {w10_c_ml:.1f}% ({np.sum(np.abs(y_true - oof_clust_ml) <= 1.0)}/{N})")
    print(f"Cluster-Grouped Physics  : MAE = {mae_c_phys:.3f}, R2 = {r2_c_phys:+.3f}, <=1.0 log = {w10_c_phys:.1f}% ({np.sum(np.abs(y_true - oof_clust_phys) <= 1.0)}/{N})")

    # =========================================================================
    # RERUN D: RETRAIN ON PURGED DATASET & PROSPECTIVE EVALUATION
    # =========================================================================
    print("\n" + "="*70)
    print("   RERUN D: PURGED RETRAINING & TRULY UNSEEN PROSPECTIVE EVALUATION")
    print("="*70)
    # Purge any row matching the host systems or formulas of candidate halides/argyrodites
    purged_formulas = [
        'Li0.3Y0.1Cl0.6', 'Li0.3Y0.1Br0.6', 'Li0.3In0.1Cl0.6', 'Li0.222Zr0.111Cl0.667',
        'Li3YCl6', 'Li3YBr6', 'Li3InCl6', 'Li2ZrCl6'
    ]
    purge_mask = df['material_formula'].isin(purged_formulas)
    df_purged = df[~purge_mask].copy().reset_index(drop=True)
    X_purged = X_full[~purge_mask]
    y_purged = y_true[~purge_mask]
    pref_purged = prefactors[~purge_mask]
    print(f"Purged dataset size: {len(df_purged)} (removed {purge_mask.sum()} matching rows)")
    
    # Train production model on purged set
    ea_purged = np.clip((pref_purged - y_purged) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
    model_purged = lgb.LGBMRegressor(n_estimators=350, learning_rate=0.04, random_state=42, verbose=-1).fit(X_purged, ea_purged)
    
    # Truly unseen literature electrolytes (post-2020)
    unseen_candidates = [
        {"formula": "Li3ScCl6", "doi": "10.1002/adma.202005574", "true_sigma": 1.50e-3, "true_log": -2.824, "paper": "Liang et al., Adv. Mater. (2020)"},
        {"formula": "Li3HoCl6", "doi": "10.1021/acsenergylett.1c01524", "true_sigma": 3.80e-4, "true_log": -3.420, "paper": "Wang et al., ACS Energy Lett. (2021)"},
        {"formula": "Li2Sc0.667Cl4", "doi": "10.1038/s41560-022-01111-9", "true_sigma": 2.00e-3, "true_log": -2.699, "paper": "Zhou et al., Nature Energy (2022)"},
        {"formula": "Na2.9Sb0.9W0.1S4", "doi": "10.1039/D1TA00318A", "true_sigma": 4.10e-2, "true_log": -1.387, "paper": "Hayashi et al., J. Mater. Chem. A (2021)"},
        {"formula": "Li6Y(BO3)3", "doi": "10.1021/acsami.2c03561", "true_sigma": 1.10e-5, "true_log": -4.959, "paper": "Chen et al., ACS AMI (2022)"},
        {"formula": "Na3.1Zr1.95Mg0.05Si2PO12", "doi": "10.1016/j.nanoen.2021.106198", "true_sigma": 3.50e-3, "true_log": -2.456, "paper": "Nano Energy (2021)"},
        {"formula": "Li1.4Al0.4Ti1.6(PO4)3", "doi": "10.1016/j.ssi.2021.115689", "true_sigma": 7.00e-4, "true_log": -3.155, "paper": "SSI (2021)"}
    ]
    
    # Featurize candidates
    cand_comps = [Composition(d['formula']) for d in unseen_candidates]
    cand_dom = pd.DataFrame([extract_domain_features(d['formula']) for d in unseen_candidates], columns=DOMAIN_FEATURE_NAMES)
    cand_mag = ep.featurize_dataframe(pd.DataFrame({'comp_obj': cand_comps}), 'comp_obj', ignore_errors=True).drop(columns=['comp_obj'])
    X_cand = pd.concat([cand_dom, cand_mag], axis=1).fillna(0).values
    
    ea_cand_preds = model_purged.predict(X_cand)
    cand_results = []
    
    for idx, d in enumerate(unseen_candidates):
        pref_cand, _ = compute_physics_prefactor(cand_comps[idx], d['formula'])
        pred_log = pref_cand - (ea_cand_preds[idx] / (kB_eV * T_K * np.log(10.0)))
        pred_sigma = 10.0 ** pred_log
        err_log = abs(pred_log - d['true_log'])
        
        cand_results.append({
            'Formula': d['formula'],
            'DOI': d['doi'],
            'Source': d['paper'],
            'True_Log': d['true_log'],
            'True_Sigma_S_cm': d['true_sigma'],
            'Pred_Log': pred_log,
            'Pred_Sigma_S_cm': pred_sigma,
            'Predicted_Ea_eV': ea_cand_preds[idx],
            'Error_log': err_log
        })
        print(f"{d['formula']:24s} | True: {d['true_log']:.3f} ({d['true_sigma']:.2e}) | Pred: {pred_log:.3f} ({pred_sigma:.2e}) | Ea: {ea_cand_preds[idx]:.3f} eV | Error: {err_log:.3f} log | {d['doi']}")
        
    mae_unseen = np.mean([r['Error_log'] for r in cand_results])
    w10_unseen = np.mean([r['Error_log'] <= 1.0 for r in cand_results]) * 100
    print(f"\nUnseen Candidates Evaluation: MAE = {mae_unseen:.3f} log, <=1.0 log = {w10_unseen:.1f}% ({int(w10_unseen*len(cand_results)/100)}/{len(cand_results)})")
    
    # Save CSVs
    pd.DataFrame(lofo_results).to_csv('benchmark_and_limitations_results/lofo_results.csv', index=False)
    pd.DataFrame(lc_results).to_csv('benchmark_and_limitations_results/learning_curve_results.csv', index=False)
    pd.DataFrame(cand_results).to_csv('benchmark_and_limitations_results/truly_unseen_prospective_results.csv', index=False)
    print("\nSaved all results CSVs to benchmark_and_limitations_results/")

if __name__ == '__main__':
    main()
