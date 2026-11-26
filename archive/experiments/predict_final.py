
import sys
import math
import json
import joblib
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

from pymatgen.core import Structure
from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
from matminer.featurizers.composition import ElementProperty

print('Starting prediction...')

# Load model columns
base_models = joblib.load('final_models/pretrained_models/v5_base_models.pkl')
meta_model = joblib.load('final_models/pretrained_models/v5_meta_model.pkl')
model_A = joblib.load('final_models/pretrained_models/v5_model2_A.pkl')

expected_cols = base_models['lgb'].feature_name_
print('Length of expected columns:', len(expected_cols))

# Load structure
cif_path = 'target_material.cif'
try:
    st = Structure.from_file(cif_path)
    comp = st.composition
except Exception as e:
    print('Failed to parse CIF:', e)
    sys.exit(1)

feats = {}

# 1. MAGPIE and COMP
try:
    ep = ElementProperty.from_preset('magpie')
    for l, v in zip(ep.feature_labels(), ep.featurize(comp)):
        feats['magpie_' + l] = v
except Exception as e:
    print('Magpie block failed', e)

try:
    feats['comp_li_fraction'] = comp.get_atomic_fraction('Li')
    feats['comp_n_elements'] = len(comp.elements)
    feats['comp_n_sites_ratio'] = comp.num_atoms / max(len(comp.elements), 1)
except: pass

# 2. CIF
feats['cif_lat_a'] = st.lattice.a
feats['cif_lat_b'] = st.lattice.b
feats['cif_lat_c'] = st.lattice.c
feats['cif_lat_alpha'] = st.lattice.alpha
feats['cif_lat_beta'] = st.lattice.beta
feats['cif_lat_gamma'] = st.lattice.gamma
feats['cif_lat_vol'] = st.lattice.volume

try:
    df_feat = DensityFeatures()
    for n, v in zip(df_feat.feature_labels(), df_feat.featurize(st)):
        feats['cif_dens_' + n] = v
except: pass
try:
    gs_feat = GlobalSymmetryFeatures()
    for n, v in zip(gs_feat.feature_labels(), gs_feat.featurize(st)):
        feats['cif_sym_' + n] = v
except: pass

df = pd.DataFrame([feats])

for col in expected_cols:
    if col not in df.columns:
        df[col] = 0.0

df = df[expected_cols]

pred_A = model_A.predict(df)[0]
X_meta = pd.DataFrame()
for name, m in base_models.items():
    if name in ['lgb','xgb','cat','hgb']:
        X_meta[name] = m.predict(df)
pred_Ea = meta_model.predict(X_meta)[0]

print('RESULTS:')
print('A (log10):', pred_A)
print('Ea (eV):', pred_Ea)

k_B = 8.617333262145e-5
TEMP = 298.15
A_real = 10 ** pred_A
cond = A_real * math.exp(-pred_Ea / (k_B * TEMP))
print('Ionic Conductivity at 298.15K:', cond, 'S/cm')

