import joblib
import pandas as pd
import numpy as np
import json
from pathlib import Path

try:
    model = joblib.load(r'final_models\pretrained_models\v6_corrector_model.pkl')
    cols = model.feature_name_ if hasattr(model, 'feature_name_') else model.booster_.feature_name()
    imp = model.feature_importances_ if hasattr(model, 'feature_importances_') else np.ones(len(cols))
    top_idx = np.argsort(imp)[::-1][:10]
    top_features = [{"feature": cols[i], "importance": float(imp[i])} for i in top_idx]
    
    df = pd.read_csv(r'datasets\v5_343_descriptors_ordered.csv', nrows=0)
    f = [c for c in df.columns if c not in ['material_id', 'formula_pretty']]
    struc = [c for c in f if 'cif' in c.lower() or 'voro' in c.lower() or 'bond' in c.lower() or 'coord' in c.lower() or 'vol' in c.lower() or 'dens' in c.lower() or 'gpa' in c.lower() or 'modulus' in c.lower()]
    comp = [c for c in f if c not in struc]
    
    res = {
        "top_features": top_features,
        "total_features": len(f),
        "struc_count": len(struc),
        "comp_count": len(comp),
        "struc_pct": len(struc) / len(f) * 100,
        "comp_pct": len(comp) / len(f) * 100
    }
    
    with open('model_stats.json', 'w') as out:
        json.dump(res, out)
except Exception as e:
    with open('model_stats.json', 'w') as out:
        out.write(str(e))
