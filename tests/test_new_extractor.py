import joblib
import pandas as pd
import numpy as np
from pymatgen.core import Structure
from Feature_Extraction_343 import SSEFeatureExtractor
import warnings
warnings.filterwarnings('ignore')

try:
    s = Structure.from_file('target_material.cif')
    formula = s.composition.reduced_formula
    print(f"Processing Formula: {formula}")

    extractor = SSEFeatureExtractor()
    features = extractor.extract_from_composition(formula)
    
    base_models = joblib.load('final_models/pretrained_models/v5_base_models.pkl')
    mlp_models = joblib.load('final_models/pretrained_models/v5_mlp_models.pkl')
    meta_model = joblib.load('final_models/pretrained_models/v5_meta_model.pkl')
    try:
        qt = joblib.load('final_models/pretrained_models/v5_quantile_transformer.pkl')
    except:
        qt = None

    expected_features = base_models['cat'].feature_names_ if 'cat' in base_models else base_models['lgb'].feature_name_
    
    df = pd.DataFrame([features])
    missing = 0
    for col in expected_features:
        if col not in df.columns:
            df[col] = 0.0
            missing += 1
            
    print(f"Features Extracted: {len(features)} | Model expects: {len(expected_features)} | Padded: {missing}")
    
    X_pred = df[expected_features].copy()
    
    base_preds = np.zeros((1, 7))
    idx = 0
    for name, m in base_models.items():
        base_preds[:, idx] = m.predict(X_pred)[0]
        idx += 1
    
    if qt is not None:
        X_qt = qt.transform(X_pred)
    else:
        X_qt = X_pred.values

    for name, m in mlp_models.items():
        if hasattr(m, 'predict'):
            base_preds[:, idx] = m.predict(X_qt)[0]
        idx += 1
        
    log_pred = meta_model.predict(base_preds)[0]
    ea_pred = np.clip(np.expm1(log_pred) / 10.0, 0.005, 5.0)
    conductivity_rt = ((1 / (np.exp(ea_pred / 0.02585))) * 1000)
    
    print("-" * 50)
    print(f"PREDICTION RESULT FOR Li3PS4 (using newly restored feature extractor):")
    print(f"Activation Energy (Ea): {ea_pred:.3f} eV")
    print(f"Predicted Ionic Conductivity: {conductivity_rt:.2e} S/cm")
    print("-" * 50)

except Exception as e:
    import traceback
    traceback.print_exc()