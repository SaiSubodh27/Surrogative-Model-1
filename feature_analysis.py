import joblib
import pandas as pd
import numpy as np

def classify_feature(f):
    f_lower = f.lower()
    if any(x in f_lower for x in ['cif', 'voro', 'bond', 'coord', 'vol', 'dens', 'gpa', 'modulus', 'lat_']):
        return 'Structural'
    return 'Compositional'

print("--- ANALYZING v5 BASE MODEL (Level-0 LGBM) ---")
base_models = joblib.load(r'final_models\pretrained_models\v5_base_models.pkl')
lgbm_v5 = base_models['lgb']
cols_v5 = lgbm_v5.feature_name_
imp_v5 = lgbm_v5.feature_importances_
top80_idx_v5 = np.argsort(imp_v5)[::-1][:80]
top80_cols_v5 = [cols_v5[i] for i in top80_idx_v5]

struc_v5 = [f for f in top80_cols_v5 if classify_feature(f) == 'Structural']
comp_v5 = [f for f in top80_cols_v5 if classify_feature(f) == 'Compositional']

print(f"Top 80 Features v5 - Structural: {len(struc_v5)} ({len(struc_v5)/80*100:.1f}%)")
print(f"Top 80 Features v5 - Compositional: {len(comp_v5)} ({len(comp_v5)/80*100:.1f}%)")
print("\nTop 15 Features (v5):")
for i in range(15):
    f_name = top80_cols_v5[i]
    print(f" {i+1}. {f_name} ({classify_feature(f_name)}) - Importance: {imp_v5[top80_idx_v5[i]]}")


print("\n--- ANALYZING v6 OBLIEX CORRECTOR ---")
v6_corrector = joblib.load(r'final_models\pretrained_models\v6_corrector_model.pkl')
cols_v6 = v6_corrector.feature_name_ if hasattr(v6_corrector, 'feature_name_') else v6_corrector.booster_.feature_name()
imp_v6 = v6_corrector.feature_importances_ if hasattr(v6_corrector, 'feature_importances_') else np.ones(len(cols_v6))
top_idx_v6 = np.argsort(imp_v6)[::-1]
# OBLiEx corrector uses 81 features. Let's look at all of them.
top_cols_v6 = [cols_v6[i] for i in top_idx_v6]

struc_v6 = [f for f in top_cols_v6 if classify_feature(f) == 'Structural']
comp_v6 = [f for f in top_cols_v6 if classify_feature(f) == 'Compositional']

print(f"Total v6 Features: {len(top_cols_v6)}")
print(f"v6 Features - Structural: {len(struc_v6)} ({len(struc_v6)/len(top_cols_v6)*100:.1f}%)")
print(f"v6 Features - Compositional: {len(comp_v6)} ({len(comp_v6)/len(top_cols_v6)*100:.1f}%)")
print("\nTop 15 Features (v6):")
for i in range(min(15, len(top_idx_v6))):
    f_name = top_cols_v6[i]
    print(f" {i+1}. {f_name} ({classify_feature(f_name)}) - Importance: {imp_v6[top_idx_v6[i]]}")
