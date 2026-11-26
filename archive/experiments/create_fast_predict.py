import warnings
warnings.filterwarnings('ignore')
import joblib
import json
import pandas as pd
import numpy as np
from pathlib import Path
from pymatgen.core import Structure
from pymatgen.analysis.local_env import VoronoiNN
from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
from matminer.featurizers.composition import ElementProperty

with open('temp_required_cols.json') as jsf:
    EXPECTED_FEATURES = json.load(jsf)

def generate_magpie_features(comp):
    ep_feat = ElementProperty.from_preset('magpie')
    feats = {}
    try:
        vals = ep_feat.featurize(comp)
        labels = ep_feat.feature_labels()
        for l, v in zip(labels, vals):
            feats['magpie_' + l] = v
    except:
        pass
    feats['comp_li_fraction'] = comp.get_atomic_fraction('Li')
    feats['comp_n_elements'] = len(comp.elements)
    feats['comp_n_sites_ratio'] = comp.num_atoms / max(len(comp.elements), 1)
    return feats

def extract_features(cif_path):
    st = Structure.from_file(cif_path)
    comp = st.composition
    feats = {}
    feats.update(generate_magpie_features(comp))
    feats['cif_lat_a'] = st.lattice.a
    feats['cif_lat_b'] = st.lattice.b
    feats['cif_lat_c'] = st.lattice.c
    feats['cif_lat_alpha'] = st.lattice.alpha
    feats['cif_lat_beta'] = st.lattice.beta
    feats['cif_lat_gamma'] = st.lattice.gamma
    feats['cif_lat_vol'] = st.lattice.volume

    try:
        df_feat = DensityFeatures()
        for name, val in zip(df_feat.feature_labels(), df_feat.featurize(st)):
            feats['cif_dens_' + name] = val
    except: pass

    df = pd.DataFrame([feats])
    for col in EXPECTED_FEATURES:
        if col not in df.columns:
            df[col] = 0.0
            
    df = df[EXPECTED_FEATURES]
    
    base_models = joblib.load('final_models/pretrained_models/v5_base_models.pkl')
    meta_model = joblib.load('final_models/pretrained_models/v5_meta_model.pkl')
    pred_A = joblib.load('final_models/pretrained_models/v5_model2_A.pkl').predict(df)[0]
    
    X_meta = pd.DataFrame()
    for name, m in base_models.items():
        if name in ['lgb','xgb','cat','hgb']:
            X_meta[name] = m.predict(df)
            
    pred_Ea = meta_model.predict(X_meta)[0]
    
    print('Predicted Pre-exponential Factor (log10 A): {:.4f}'.format(pred_A))
    print('Predicted Activation Energy (Ea): {:.4f} eV'.format(pred_Ea))
    
    k_B = 8.617333262145e-5
    TEMP = 298.15
    import math
    A_real = 10 ** pred_A
    cond = A_real * math.exp(-pred_Ea / (k_B * TEMP))
    print('Predicted Ionic Conductivity at 298.15K: {:.4e} S/cm'.format(cond))
    print('Log10(Conductivity): {:.4f}'.format(math.log10(cond)))

if __name__ == '__main__':
    extract_features('target_material.cif')
