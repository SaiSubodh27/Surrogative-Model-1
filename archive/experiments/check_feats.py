import pickle
import sys

try:
    with open('final_models/pretrained_models/v5_base_models.pkl', 'rb') as f:
        models = pickle.load(f)
    print("KEYS:", list(models.keys()))
    print("LGB names:", models['lgb'].feature_name()[:3] if hasattr(models['lgb'], 'feature_name') else getattr(models['lgb'], 'feature_name_', ['N/A'])[:3])
    print("XGB names:", models['xgb'].feature_names[:3] if hasattr(models['xgb'], 'feature_names') else ['N/A'])
    print("CAT names:", models['cat'].feature_names_[:3] if hasattr(models['cat'], 'feature_names_') else ['N/A'])
except Exception as e:
    print("ERROR:", str(e))
