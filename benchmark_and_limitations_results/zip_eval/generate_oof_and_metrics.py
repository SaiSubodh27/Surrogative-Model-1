#!/usr/bin/env python3
import sys
sys.path.append('benchmark_and_limitations_results/zip_eval')
import time
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
from sklearn.ensemble import ExtraTreesRegressor
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score, precision_score, recall_score, f1_score
from scipy.stats import spearmanr
from scipy.optimize import least_squares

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

def main():
    df_raw = pd.read_csv('benchmark_and_limitations_results/zip_eval/materialformula_LiNa_afterSD.csv')
    outlier_mask = df_raw['log_new_value'] > -1.0
    df = df_raw[~outlier_mask].copy().reset_index(drop=True)
    N = len(df)
    
    df['group'] = df['material_formula'].apply(get_base_chem_system)
    df['comp_obj'] = df['material_formula'].apply(Composition)
    
    # Features
    domain_feats = [extract_domain_features(f) for f in df['material_formula']]
    df_dom = pd.DataFrame(domain_feats, columns=DOMAIN_FEATURE_NAMES)
    ep = ElementProperty.from_preset(preset_name='magpie')
    ep.set_n_jobs(1)
    df_mag = ep.featurize_dataframe(df[['comp_obj']], 'comp_obj', ignore_errors=True).drop(columns=['comp_obj'])
    X_full = pd.concat([df_dom, df_mag], axis=1).fillna(0).values
    y_true = df['log_new_value'].values
    groups = df['group'].values
    
    # Precompute physical variables
    phys_records = []
    nu_ref = 1.0e13
    kappa = 2.0
    for idx, row in df.iterrows():
        c = row['comp_obj']
        n_atoms = sum(c.values())
        li_cnt = c.get('Li', 0.0)
        na_cnt = c.get('Na', 0.0)
        is_na = 1.0 if na_cnt > li_cnt else 0.0
        m_mob = 22.98977 if is_na == 1.0 else 6.941
        x_mob = (li_cnt + na_cnt) / n_atoms
        anion_list = [e for e in c.elements if e.symbol not in ['Li', 'Na', 'K', 'Rb', 'Cs', 'Mg', 'Ca', 'Sr', 'Ba']]
        anion_atoms = sum(c.get(e.symbol, 0.0) for e in anion_list)
        x_anion = max(anion_atoms / n_atoms, 0.01)
        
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
        theta = np.clip(x_mob / (kappa * x_anion), 0.02, 0.98)
        vac_term = np.log10(1.0 - theta)
        a_jump_cm = (theta / n_cm3) ** (1/3)
        a2_jump = a_jump_cm ** 2
        nu_scaled = nu_ref * np.sqrt(6.941 / m_mob)
        carrier_term = np.log10(n_cm3 * (q_C**2) / (kB_J * T_K))
        jump_term = np.log10(a2_jump * nu_scaled / 6.0)
        
        phys_records.append({
            'carrier_term': carrier_term,
            'jump_term': jump_term,
            'vac_term': vac_term,
            'is_na': is_na,
            'n_cm3': n_cm3,
            'a2_jump': a2_jump,
            'nu_scaled': nu_scaled,
            'theta': theta
        })
    df_p = pd.DataFrame(phys_records)
    
    # 10 Folds
    gkf = GroupKFold(n_splits=10)
    folds = list(gkf.split(X_full, y_true, groups))
    
    fold_ids = np.zeros(N, dtype=int)
    p_plain_ml = np.zeros(N)
    p_phys_b1 = np.zeros(N)
    p_phys_bfit = np.zeros(N)
    p_ab1 = np.zeros(N)
    p_ab2 = np.zeros(N)
    p_ab3 = np.zeros(N)
    p_ab4 = np.zeros(N)
    p_ab5 = np.zeros(N)
    
    mean_carrier = df_p['carrier_term'].mean()
    a2_fixed = (3.0e-8) ** 2
    
    for f_idx, (tr, te) in enumerate(folds):
        fold_ids[te] = f_idx + 1
        
        # Plain ML
        et_ml = ExtraTreesRegressor(n_estimators=300, max_depth=16, random_state=42, n_jobs=-1).fit(X_full[tr], y_true[tr])
        lgb_ml = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_full[tr], y_true[tr])
        cb_ml = CatBoostRegressor(iterations=350, learning_rate=0.04, depth=6, random_seed=42, verbose=0).fit(X_full[tr], y_true[tr])
        p_plain_ml[te] = (et_ml.predict(X_full[te]) + lgb_ml.predict(X_full[te]) + cb_ml.predict(X_full[te])) / 3.0
        
        # Physics beta=1
        pre_tr = df_p.iloc[tr]['carrier_term'].values + df_p.iloc[tr]['jump_term'].values + df_p.iloc[tr]['vac_term'].values + 0.30
        ea_tr = np.clip((pre_tr - y_true[tr]) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
        
        et_p = ExtraTreesRegressor(n_estimators=300, max_depth=16, random_state=42, n_jobs=-1).fit(X_full[tr], ea_tr)
        lgb_p = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_full[tr], ea_tr)
        cb_p = CatBoostRegressor(iterations=350, learning_rate=0.04, depth=6, random_seed=42, verbose=0).fit(X_full[tr], ea_tr)
        ea_te = (et_p.predict(X_full[te]) + lgb_p.predict(X_full[te]) + cb_p.predict(X_full[te])) / 3.0
        pre_te = df_p.iloc[te]['carrier_term'].values + df_p.iloc[te]['jump_term'].values + df_p.iloc[te]['vac_term'].values + 0.30
        p_phys_b1[te] = pre_te - (ea_te / (kB_eV * T_K * np.log(10.0)))
        
        # Physics fitted beta
        ea_tr_pred = (et_p.predict(X_full[tr]) + lgb_p.predict(X_full[tr]) + cb_p.predict(X_full[tr])) / 3.0
        denom = ea_tr_pred / (kB_eV * T_K * np.log(10.0))
        res = least_squares(lambda b: (pre_tr - b[0]*denom) - y_true[tr], [1.0], bounds=(0.7, 1.3))
        b_fit = float(res.x[0])
        p_phys_bfit[te] = pre_te - (b_fit * ea_te / (kB_eV * T_K * np.log(10.0)))
        
        # Ablation 1 (No carrier n)
        pre_tr_a1 = mean_carrier + df_p.iloc[tr]['jump_term'].values + df_p.iloc[tr]['vac_term'].values + 0.30
        ea_tr_a1 = np.clip((pre_tr_a1 - y_true[tr]) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
        m_a1 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_full[tr], ea_tr_a1)
        p_ab1[te] = (mean_carrier + df_p.iloc[te]['jump_term'].values + df_p.iloc[te]['vac_term'].values + 0.30) - (m_a1.predict(X_full[te]) / (kB_eV * T_K * np.log(10.0)))
        
        # Ablation 2 (No vac)
        pre_tr_a2 = df_p.iloc[tr]['carrier_term'].values + df_p.iloc[tr]['jump_term'].values + 0.30
        ea_tr_a2 = np.clip((pre_tr_a2 - y_true[tr]) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
        m_a2 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_full[tr], ea_tr_a2)
        p_ab2[te] = (df_p.iloc[te]['carrier_term'].values + df_p.iloc[te]['jump_term'].values + 0.30) - (m_a2.predict(X_full[te]) / (kB_eV * T_K * np.log(10.0)))
        
        # Ablation 3 (No mass scale)
        jump_no_mass_tr = np.log10(df_p.iloc[tr]['a2_jump'].values * nu_ref / 6.0)
        pre_tr_a3 = df_p.iloc[tr]['carrier_term'].values + jump_no_mass_tr + df_p.iloc[tr]['vac_term'].values + 0.30
        ea_tr_a3 = np.clip((pre_tr_a3 - y_true[tr]) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
        m_a3 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_full[tr], ea_tr_a3)
        jump_no_mass_te = np.log10(df_p.iloc[te]['a2_jump'].values * nu_ref / 6.0)
        p_ab3[te] = (df_p.iloc[te]['carrier_term'].values + jump_no_mass_te + df_p.iloc[te]['vac_term'].values + 0.30) - (m_a3.predict(X_full[te]) / (kB_eV * T_K * np.log(10.0)))
        
        # Ablation 4 (No offset)
        pre_tr_a4 = df_p.iloc[tr]['carrier_term'].values + df_p.iloc[tr]['jump_term'].values + df_p.iloc[tr]['vac_term'].values
        ea_tr_a4 = np.clip((pre_tr_a4 - y_true[tr]) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
        m_a4 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_full[tr], ea_tr_a4)
        p_ab4[te] = (df_p.iloc[te]['carrier_term'].values + df_p.iloc[te]['jump_term'].values + df_p.iloc[te]['vac_term'].values) - (m_a4.predict(X_full[te]) / (kB_eV * T_K * np.log(10.0)))
        
        # Ablation 5 (Fixed a=3.0A)
        jump_fixed_tr = np.log10(a2_fixed * df_p.iloc[tr]['nu_scaled'].values / 6.0)
        pre_tr_a5 = df_p.iloc[tr]['carrier_term'].values + jump_fixed_tr + df_p.iloc[tr]['vac_term'].values + 0.30
        ea_tr_a5 = np.clip((pre_tr_a5 - y_true[tr]) * (kB_eV * T_K * np.log(10.0)), 0.12, 1.45)
        m_a5 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_full[tr], ea_tr_a5)
        jump_fixed_te = np.log10(a2_fixed * df_p.iloc[te]['nu_scaled'].values / 6.0)
        p_ab5[te] = (df_p.iloc[te]['carrier_term'].values + jump_fixed_te + df_p.iloc[te]['vac_term'].values + 0.30) - (m_a5.predict(X_full[te]) / (kB_eV * T_K * np.log(10.0)))

    # Save OOF Predictions CSV
    df_oof = pd.DataFrame({
        'formula': df['material_formula'],
        'group': df['group'],
        'fold': fold_ids,
        'true_log_sigma': y_true,
        'pred_plain_ml': p_plain_ml,
        'pred_physics_beta1': p_phys_b1,
        'pred_physics_beta_fit': p_phys_bfit,
        'pred_ab1_nocarrier': p_ab1,
        'pred_ab2_novacancy': p_ab2,
        'pred_ab3_nomass': p_ab3,
        'pred_ab4_nooffset': p_ab4,
        'pred_ab5_fixedjump': p_ab5
    })
    oof_path = 'benchmark_and_limitations_results/zip_eval/oof_predictions_grouped_cv.csv'
    df_oof.to_csv(oof_path, index=False)
    print(f"Saved OOF predictions to {oof_path}")
    
    # Compute Ranking & Classification Metrics
    rho_ml, pval_ml = spearmanr(y_true, p_plain_ml)
    rho_p1, pval_p1 = spearmanr(y_true, p_phys_b1)
    
    # Classification: Superionic conductor threshold log10(sigma) >= -3.0 (sigma >= 1 mS/cm)
    y_true_binary = (y_true >= -3.0).astype(int)
    n_super = np.sum(y_true_binary)
    
    pred_ml_binary = (p_plain_ml >= -3.0).astype(int)
    prec_ml = precision_score(y_true_binary, pred_ml_binary)
    rec_ml = recall_score(y_true_binary, pred_ml_binary)
    f1_ml = f1_score(y_true_binary, pred_ml_binary)
    
    pred_p1_binary = (p_phys_b1 >= -3.0).astype(int)
    prec_p1 = precision_score(y_true_binary, pred_p1_binary)
    rec_p1 = recall_score(y_true_binary, pred_p1_binary)
    f1_p1 = f1_score(y_true_binary, pred_p1_binary)
    
    print("\n--- RANKING & TOP-END SUPERIONIC CLASSIFICATION METRICS (sigma >= 1 mS/cm, N_true = %d) ---" % n_super)
    print(f"Spearman Rank Correlation: Plain ML = {rho_ml:.4f} | Physics-Hybrid = {rho_p1:.4f}")
    print(f"Plain ML       : Precision = {prec_ml:.3f}, Recall = {rec_ml:.3f}, F1 = {f1_ml:.3f} (Predicted {np.sum(pred_ml_binary)})")
    print(f"Physics-Hybrid : Precision = {prec_p1:.3f}, Recall = {rec_p1:.3f}, F1 = {f1_p1:.3f} (Predicted {np.sum(pred_p1_binary)})")
    
    # Uncleaned N=971 baseline check
    print("\nRunning Uncleaned N=971 Baseline...")
    df_raw['group'] = df_raw['material_formula'].apply(get_base_chem_system)
    domain_feats_raw = [extract_domain_features(f) for f in df_raw['material_formula']]
    df_dom_raw = pd.DataFrame(domain_feats_raw, columns=DOMAIN_FEATURE_NAMES)
    df_raw['comp_obj'] = df_raw['material_formula'].apply(Composition)
    df_mag_raw = ep.featurize_dataframe(df_raw[['comp_obj']], 'comp_obj', ignore_errors=True).drop(columns=['comp_obj'])
    X_raw = pd.concat([df_dom_raw, df_mag_raw], axis=1).fillna(0).values
    y_raw = df_raw['log_new_value'].values
    groups_raw = df_raw['group'].values
    
    gkf_raw = GroupKFold(n_splits=10)
    p_raw_ml = np.zeros(len(df_raw))
    for tr, te in gkf_raw.split(X_raw, y_raw, groups_raw):
        lgb_r = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1).fit(X_raw[tr], y_raw[tr])
        p_raw_ml[te] = lgb_r.predict(X_raw[te])
    mae_raw = mean_absolute_error(y_raw, p_raw_ml)
    r2_raw = r2_score(y_raw, p_raw_ml)
    w10_raw = np.mean(np.abs(y_raw - p_raw_ml) <= 1.0) * 100
    print(f"Uncleaned N=971 Grouped CV (LGBM): MAE = {mae_raw:.3f}, R2 = {r2_raw:+.3f}, <=1.0 log = {w10_raw:.1f}% ({np.sum(np.abs(y_raw - p_raw_ml) <= 1.0)}/971)")

    # Timing Profiling
    print("\nTiming Profiling (Single vs Batched on 1 CPU Core)...")
    single_formula = 'Li10GeP2S12'
    t0 = time.perf_counter()
    for _ in range(50):
        c = Composition(single_formula)
        df_feats = extract_domain_features(single_formula)
        # Magpie single
        _ = ep.featurize(c)
    t_single_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0
    print(f"Single item total featurization: {t_single_ms:.2f} ms")

if __name__ == '__main__':
    main()
