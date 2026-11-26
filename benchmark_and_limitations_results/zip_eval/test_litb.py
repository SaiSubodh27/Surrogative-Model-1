import sys; sys.path.append('benchmark_and_limitations_results/zip_eval')
import pandas as pd, numpy as np
from pymatgen.core import Composition
import joblib

def clean_comp(f):
    try:
        f_clean = str(f).replace('*', '').replace(' ', '')
        return Composition(f_clean)
    except:
        return None

bundle = joblib.load('final_models/piml_v2_ensemble_bundle.pkl')
feature_names = bundle['feature_names']
et = bundle['et']
lgb_m = bundle['lgb']
cb = bundle['cb']
meta = bundle['meta']

from matminer.featurizers.composition import ElementProperty
ep = ElementProperty.from_preset(preset_name='magpie')
ep.set_n_jobs(1)

from train_piml_v2_ultimate import extract_domain_features, DOMAIN_FEATURE_NAMES, DENSITY_ESTIMATES, kB_eV, kB_J, T, q_e, NA

def predict_v4(formulas, mobile_ions=None):
    valid_mask = []
    comp_objs = []
    for f in formulas:
        c = clean_comp(f)
        if c is not None:
            valid_mask.append(True)
            comp_objs.append(c)
        else:
            valid_mask.append(False)
            
    clean_formulas = [str(f).replace('*', '').replace(' ', '') for f, v in zip(formulas, valid_mask) if v]
    if mobile_ions is not None:
        mobile_ions = [m for m, v in zip(mobile_ions, valid_mask) if v]
        
    df_temp = pd.DataFrame({'material_formula': clean_formulas, 'comp_obj': comp_objs})
    
    # Domain features
    domain_feats = [extract_domain_features(f) for f in df_temp['material_formula']]
    df_dom = pd.DataFrame(domain_feats, columns=DOMAIN_FEATURE_NAMES)
    
    # Magpie features
    df_mag = ep.featurize_dataframe(df_temp[['comp_obj']], 'comp_obj', ignore_errors=True).drop(columns=['comp_obj'])
    
    X_full = pd.concat([df_dom, df_mag], axis=1).fillna(0)[feature_names].values
    
    # Predict Ea using ensemble
    pred_et = et.predict(X_full)
    pred_lgb = lgb_m.predict(X_full)
    pred_cb = cb.predict(X_full)
    S = np.column_stack([pred_et, pred_lgb, pred_cb])
    ea_pred = meta.predict(S)
    
    # Compute physical conductivity via Nernst-Einstein
    sigmas = []
    log_sigmas = []
    
    for idx, f in enumerate(clean_formulas):
        c = df_temp.loc[idx, 'comp_obj']
        ion = mobile_ions[idx] if mobile_ions is not None else ('Na' if 'Na' in f else 'Li')
        mob_cnt = max(c.get(ion, 0.0), 0.01)
        
        el_syms = set(e.symbol for e in c.elements)
        if 'S' in el_syms and 'O' not in el_syms:
            fam = 'Sulfide'
            D0 = 1.5e-3
        elif any(x in el_syms for x in ['Cl', 'Br', 'I', 'F']) and 'O' not in el_syms and 'S' not in el_syms:
            fam = 'Halide'
            D0 = 1.2e-3
        elif 'O' in el_syms and 'S' not in el_syms:
            fam = 'Oxide'
            D0 = 8.0e-4
        elif 'O' in el_syms and 'S' in el_syms:
            fam = 'Oxysulfide'
            D0 = 1.2e-3
        else:
            fam = 'Other'
            D0 = 1.0e-3
            
        rho = DENSITY_ESTIMATES.get(fam, 3.5)
        M = c.weight
        n = (rho * NA * mob_cnt) / M
        
        m_ion = 22.99 if ion == 'Na' else (6.94 if ion == 'Li' else 16.0)
        D0_scaled = D0 * np.sqrt(6.94 / m_ion)
        
        Ea = ea_pred[idx]
        D = D0_scaled * np.exp(-Ea / (kB_eV * T))
        sigma = (n * (q_e**2) * D) / (kB_J * T)
        log_s = np.log10(max(sigma, 1e-25))
        
        sigmas.append(sigma)
        log_sigmas.append(log_s)
        
    return np.array(log_sigmas), np.array(sigmas), ea_pred, valid_mask

df = pd.read_csv('datasets/lithium_dataset_full_cleaned.csv')
tb_df = df[df['formula_pretty'].str.contains('Tb')].copy().reset_index(drop=True)

tb_formulas = tb_df['formula_pretty'].tolist()
log_preds, sigmas, ea_preds, valid = predict_v4(tb_formulas)

tb_df['pred_log_sigma'] = log_preds
tb_df['pred_sigma_S_cm'] = sigmas
tb_df['pred_Ea_eV'] = ea_preds

print("\n" + "="*95)
print(f"{'Formula':18s} | {'DFT Min Barrier':16s} | {'DFT Log Sigma':14s} | {'Pred Ea':10s} | {'Pred Log Sigma':15s} | {'Classification'}")
print("="*95)
for idx, r in tb_df.iterrows():
    true_b = f"{r['min_barrier']:.3f} eV"
    true_log = f"{r['log10_conductivity_300K']:.2f}"
    pred_ea = f"{r['pred_Ea_eV']:.3f} eV"
    pred_log = f"{r['pred_log_sigma']:.2f}"
    status = "POOR (Insulator)" if r['pred_log_sigma'] < -5.0 else ("SUPERIONIC" if r['pred_log_sigma'] >= -3.0 else "MODERATE")
    print(f"{r['formula_pretty']:18s} | {true_b:16s} | {true_log:14s} | {pred_ea:10s} | {pred_log:15s} | {status}")
print("="*95)
