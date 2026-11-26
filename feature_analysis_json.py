import joblib
import pandas as pd
import numpy as np
import json

def classify_feature(f):
    f_lower = f.lower()
    if any(x in f_lower for x in ['cif', 'voro', 'bond', 'coord', 'vol', 'dens', 'gpa', 'modulus', 'lat_', 'n_sites', 'packing']):
        return 'Structural/Physical'
    return 'Compositional'

res = {}

# v5
base_models = joblib.load(r'final_models\pretrained_models\v5_base_models.pkl')
lgbm_v5 = base_models['lgb']
cols_v5 = lgbm_v5.feature_name_
imp_v5 = lgbm_v5.feature_importances_
top80_idx_v5 = np.argsort(imp_v5)[::-1][:80]
top80_cols_v5 = [cols_v5[i] for i in top80_idx_v5]

struc_v5 = [f for f in top80_cols_v5 if classify_feature(f) == 'Structural/Physical']
comp_v5 = [f for f in top80_cols_v5 if classify_feature(f) == 'Compositional']

res['v5'] = {
    'total': 80,
    'structural': len(struc_v5),
    'compositional': len(comp_v5),
    'structural_pct': len(struc_v5)/80*100,
    'compositional_pct': len(comp_v5)/80*100,
    'top_20': [{"feature": top80_cols_v5[i], "type": classify_feature(top80_cols_v5[i]), "importance": float(imp_v5[top80_idx_v5[i]])} for i in range(20)]
}

# v6 OBLiEx
v6_corrector = joblib.load(r'final_models\pretrained_models\v6_corrector_model.pkl')
cols_v6 = v6_corrector.feature_name_ if hasattr(v6_corrector, 'feature_name_') else v6_corrector.booster_.feature_name()
imp_v6 = v6_corrector.feature_importances_ if hasattr(v6_corrector, 'feature_importances_') else np.ones(len(cols_v6))
top_idx_v6 = np.argsort(imp_v6)[::-1]
top_cols_v6 = [cols_v6[i] for i in top_idx_v6]

struc_v6 = [f for f in top_cols_v6 if classify_feature(f) == 'Structural/Physical']
comp_v6 = [f for f in top_cols_v6 if classify_feature(f) == 'Compositional']

res['v6'] = {
    'total': len(top_cols_v6),
    'structural': len(struc_v6),
    'compositional': len(comp_v6),
    'structural_pct': len(struc_v6)/len(top_cols_v6)*100,
    'compositional_pct': len(comp_v6)/len(top_cols_v6)*100,
    'top_20': [{"feature": top_cols_v6[i], "type": classify_feature(top_cols_v6[i]), "importance": float(imp_v6[top_idx_v6[i]])} for i in range(min(20, len(top_cols_v6)))]
}

with open('detailed_features.json', 'w') as f:
    json.dump(res, f, indent=2)
