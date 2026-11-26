import sys; sys.path.append('benchmark_and_limitations_results/zip_eval')
import pandas as pd, numpy as np
import zipfile
from pymatgen.core import Structure
import joblib

# Load production model bundle
bundle = joblib.load('final_models/piml_v2_ensemble_bundle.pkl')
feature_names = bundle['feature_names']
et = bundle['et']
lgb_m = bundle['lgb']
cb = bundle['cb']
meta = bundle['meta']

from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition
ep = ElementProperty.from_preset(preset_name='magpie')
ep.set_n_jobs(1)

from train_piml_v2_ultimate import extract_domain_features, DOMAIN_FEATURE_NAMES, DENSITY_ESTIMATES, kB_eV, kB_J, T, q_e, NA

df_15 = pd.read_csv(r'c:\Users\saisu\Downloads\15_supercell_ionic_conductivity_results.csv')
mat_ids = [m.split('_supercell')[0] for m in df_15['Material']]

zf = zipfile.ZipFile(r'c:\Users\saisu\Downloads\38510 -20261009T052547Z-1-001.zip')
names = zf.namelist()

formulas = []
densities = []

for m in mat_ids:
    matched = [n for n in names if f'{m}.cif' in n]
    cif_str = zf.read(matched[0]).decode('utf-8', errors='ignore')
    s = Structure.from_str(cif_str, fmt='cif')
    formulas.append(s.composition.reduced_formula)
    densities.append(s.density)

df_15['Formula'] = formulas
df_15['Structure_Density'] = densities

# Predict using V4 Model
df_temp = pd.DataFrame({'material_formula': formulas, 'comp_obj': [Composition(f) for f in formulas]})
domain_feats = [extract_domain_features(f) for f in df_temp['material_formula']]
df_dom = pd.DataFrame(domain_feats, columns=DOMAIN_FEATURE_NAMES)
df_mag = ep.featurize_dataframe(df_temp[['comp_obj']], 'comp_obj', ignore_errors=True).drop(columns=['comp_obj'])

X_full = pd.concat([df_dom, df_mag], axis=1).fillna(0)[feature_names].values

pred_et = et.predict(X_full)
pred_lgb = lgb_m.predict(X_full)
pred_cb = cb.predict(X_full)
S = np.column_stack([pred_et, pred_lgb, pred_cb])
ea_pred = meta.predict(S)

v4_sigmas = []
v4_log_sigmas = []

for idx, f in enumerate(formulas):
    c = df_temp.loc[idx, 'comp_obj']
    mob_cnt = max(c.get('Li', 0.0), 0.01)
    
    # Halide parameters
    fam = 'Halide'
    D0 = 1.2e-3
    rho = densities[idx]  # Use exact crystal density from CIF
    M = c.weight
    n = (rho * NA * mob_cnt) / M
    
    Ea = ea_pred[idx]
    D = D0 * np.exp(-Ea / (kB_eV * T))
    sigma = (n * (q_e**2) * D) / (kB_J * T)
    log_s = np.log10(max(sigma, 1e-25))
    
    v4_sigmas.append(sigma)
    v4_log_sigmas.append(log_s)

df_15['V4_Predicted_Ea_eV'] = ea_pred
df_15['V4_Predicted_Sigma_S_cm'] = v4_sigmas
df_15['V4_Predicted_Log_Sigma'] = v4_log_sigmas
df_15['Recorded_Log_Sigma'] = np.log10(df_15['Sigma_S_cm'])
df_15['Error_log_units'] = np.abs(df_15['Recorded_Log_Sigma'] - df_15['V4_Predicted_Log_Sigma'])

# Save results
out_csv = 'benchmark_and_limitations_results/supercell_15_comparison_results.csv'
df_15.to_csv(out_csv, index=False)

print("\n" + "="*115)
print(f"{'Rank':4s} | {'Material ID':12s} | {'Formula':12s} | {'MD Recorded Sigma (S/cm)':25s} | {'V4 Predicted Sigma (S/cm)':25s} | {'Error (log)':11s} | {'Quality'}")
print("="*115)
for idx, r in df_15.iterrows():
    rec_sig = f"{r['Sigma_S_cm']:.2e}"
    v4_sig = f"{r['V4_Predicted_Sigma_S_cm']:.2e}"
    err = f"{r['Error_log_units']:.2f} log"
    m_id = r['Material'].split('_supercell')[0]
    print(f"{r['Rank']:<4d} | {m_id:12s} | {r['Formula']:12s} | {rec_sig:25s} | {v4_sig:25s} | {err:11s} | {r['Quality']}")
print("="*115)

# Metrics on Reliable subset
rel = df_15[df_15['Quality'] == 'RELIABLE']
print(f"\nReliable MD Subset (n={len(rel)}):")
print(f"MAE: {rel['Error_log_units'].mean():.2f} log units")
print(f"Within 0.5 log: {(rel['Error_log_units'] <= 0.5).mean()*100:.1f}%")
print(f"Within 1.0 log: {(rel['Error_log_units'] <= 1.0).mean()*100:.1f}%")

print(f"\nOverall 15 Supercells:")
print(f"MAE: {df_15['Error_log_units'].mean():.2f} log units")
print(f"Within 0.5 log: {(df_15['Error_log_units'] <= 0.5).mean()*100:.1f}%")
print(f"Within 1.0 log: {(df_15['Error_log_units'] <= 1.0).mean()*100:.1f}%")
