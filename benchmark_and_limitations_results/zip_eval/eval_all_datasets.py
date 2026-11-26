import pandas as pd, numpy as np
from pymatgen.core import Composition
import joblib

def clean_comp(f):
    try:
        f_clean = str(f).replace('*', '').replace(' ', '')
        return Composition(f_clean)
    except:
        return None

def main():
    bundle = joblib.load('final_models/piml_v2_ensemble_bundle.pkl')
    feature_names = bundle['feature_names']
    et = bundle['et']
    lgb_m = bundle['lgb']
    cb = bundle['cb']
    meta = bundle['meta']

    from matminer.featurizers.composition import ElementProperty
    ep = ElementProperty.from_preset(preset_name='magpie')
    ep.set_n_jobs(1)  # Single process to avoid Windows spawn issues

    import sys; sys.path.append('benchmark_and_limitations_results/zip_eval')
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
            
            # Ion mass scaling
            m_ion = 22.99 if ion == 'Na' else (6.94 if ion == 'Li' else 16.0)
            D0_scaled = D0 * np.sqrt(6.94 / m_ion)
            
            Ea = ea_pred[idx]
            D = D0_scaled * np.exp(-Ea / (kB_eV * T))
            sigma = (n * (q_e**2) * D) / (kB_J * T)
            log_s = np.log10(max(sigma, 1e-25))
            
            sigmas.append(sigma)
            log_sigmas.append(log_s)
            
        return np.array(log_sigmas), np.array(sigmas), ea_pred, valid_mask

    # Run on 32 Unseen materials
    df_32 = pd.read_csv('benchmark_and_limitations_results/nernst_einstein_benchmark_results.csv')
    m32_formulas = df_32['Formula'].tolist()
    m32_ions = [x.replace('+', '').replace('-', '') for x in df_32['Mobile_Ion']]
    m32_pred_log, m32_pred_sigma, m32_ea, m32_valid_mask = predict_v4(m32_formulas, m32_ions)
    m32_true_log = df_32['True_Log_Sigma'].values[m32_valid_mask]
    m32_diff = np.abs(m32_true_log - m32_pred_log)

    print("=== 32 UNSEEN MULTI-ION BENCHMARK ===")
    print(f"MAE: {m32_diff.mean():.3f} log")
    print(f"<=0.5 log: {(m32_diff <= 0.5).mean()*100:.1f}%")
    print(f"<=1.0 log: {(m32_diff <= 1.0).mean()*100:.1f}%")
    print(f"<=2.0 log: {(m32_diff <= 2.0).mean()*100:.1f}%")

    # Run on Obliex
    df_ob = pd.read_csv('datasets/Obliex.csv')
    ob_cond = pd.to_numeric(df_ob['Ionic conductivity (S cm-1)'], errors='coerce')
    valid_ob = ~ob_cond.isna()
    df_ob = df_ob[valid_ob].reset_index(drop=True)
    ob_cond = ob_cond[valid_ob].values
    ob_formulas = df_ob['Reduced Composition'].tolist()
    ob_pred_log, ob_pred_sigma, ob_ea, ob_valid_mask = predict_v4(ob_formulas)
    ob_true_log = np.log10(ob_cond)[ob_valid_mask]
    ob_diff = np.abs(ob_true_log - ob_pred_log)

    print("\n=== OBLIEX BENCHMARK (562 materials) ===")
    print(f"Evaluated: {len(ob_diff)} valid materials")
    print(f"MAE: {ob_diff.mean():.3f} log")
    print(f"<=0.5 log: {(ob_diff <= 0.5).mean()*100:.1f}%")
    print(f"<=1.0 log: {(ob_diff <= 1.0).mean()*100:.1f}%")
    print(f"<=1.5 log: {(ob_diff <= 1.5).mean()*100:.1f}%")
    print(f"<=2.0 log: {(ob_diff <= 2.0).mean()*100:.1f}%")

if __name__ == '__main__':
    main()
