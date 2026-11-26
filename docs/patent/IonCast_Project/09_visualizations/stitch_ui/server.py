import os
import math
import joblib
import warnings
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymatgen.core import Structure

warnings.filterwarnings('ignore')

try:
    from matminer.featurizers.composition import ElementProperty
    from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
except ImportError:
    print('WARNING: matminer missing')

app = Flask(__name__)
# Enable CORS so the HTML file can make requests to this API
CORS(app)

print("Loading Machine Learning Models...")
base_models = joblib.load('final_models/pretrained_models/v5_base_models.pkl')
model_A = joblib.load('final_models/pretrained_models/v5_model2_A.pkl')
meta_Ea = joblib.load('final_models/pretrained_models/v5_meta_model.pkl')
mlp_models = joblib.load('final_models/pretrained_models/v5_mlp_models.pkl')
qt_transformer = joblib.load('final_models/pretrained_models/v5_quantile_transformer.pkl')
print("Matrix and Ensembles Loaded successfully.")

def get_magpie_features(comp):
    feats = {}
    try:
        ep = ElementProperty.from_preset('magpie')
        for l, v in zip(ep.feature_labels(), ep.featurize(comp)):
            feats['magpie_' + l] = v
    except Exception: pass
    return feats

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No .cif file uploaded"}), 400
    
    file = request.files['file']
    temp_k = float(request.form.get('temperature', 298.15))
    
    temp_path = "temp_uploaded.cif"
    file.save(temp_path)
    
    try:
        # Featurization Process
        st = Structure.from_file(temp_path)
        comp = st.composition
        formula = comp.reduced_formula
        
        feats = {}
        feats['comp_li_fraction'] = comp.get_atomic_fraction('Li')
        feats['comp_n_elements'] = len(comp.elements)
        feats['comp_n_sites_ratio'] = comp.num_atoms / max(len(comp.elements), 1)
        feats.update(get_magpie_features(comp))
        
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
        
        try:
            gs = GlobalSymmetryFeatures()
            for name, val in zip(gs.feature_labels(), gs.featurize(st)):
                feats['cif_sym_' + name] = val
        except: pass

        # Pipeline alignment
        expected_cols_base = base_models['lgb'].feature_name_
        expected_cols_A = model_A.feature_name_
        
        df = pd.DataFrame([feats])
        
        df_base = df.copy()
        for col in expected_cols_base:
            if col not in df_base.columns:
                df_base[col] = 0.0
        df_base = df_base[expected_cols_base].astype(float)
        
        df_A = df.copy()
        for col in expected_cols_A:
            if col not in df_A.columns:
                df_A[col] = 0.0
        df_A = df_A[expected_cols_A].astype(float)
        
        # Predict A
        pred_A = model_A.predict(df_A)[0]
        
        # Predict Ea branches
        base_preds = np.zeros((1, 7))
        idx = 0
        for name, model in base_models.items():
            if hasattr(model, 'feature_names_in_'): expected = model.feature_names_in_
            elif hasattr(model, 'get_booster'): expected = model.get_booster().feature_names
            elif hasattr(model, 'feature_names_'): expected = model.feature_names_
            elif hasattr(model, 'feature_name_'): expected = model.feature_name_
            else: expected = list(df_base.columns)
                
            df_curr = pd.DataFrame(columns=expected)
            for c in expected:
                c_mod = c.replace(' ', '_')
                if c in df_base.columns: df_curr[c] = df_base[c].values
                elif c_mod in df_base.columns: df_curr[c] = df_base[c_mod].values
                else: df_curr[c] = 0.0
            base_preds[:, idx] = model.predict(df_curr)[0]
            idx += 1
            
        qt_expected = qt_transformer.feature_names_in_ if hasattr(qt_transformer, 'feature_names_in_') else list(df_base.columns)
        df_qt = pd.DataFrame(columns=qt_expected)
        for c in qt_expected:
            c_mod = c.replace(' ', '_')
            if c in df_base.columns: df_qt[c] = df_base[c].values
            elif c_mod in df_base.columns: df_qt[c] = df_base[c_mod].values
            else: df_qt[c] = 0.0

        X_qt = qt_transformer.transform(df_qt)
        for name, model in mlp_models.items():
            base_preds[:, idx] = model.predict(X_qt)[0]
            idx += 1
            
        log_pred = meta_Ea.predict(base_preds)[0]
        pred_Ea = np.clip(np.expm1(log_pred) / 10.0, 0.005, 5.0)
        
        # Final Arrhenius Eq formulation
        k_B = 8.617e-5
        cond = (10 ** pred_A) * math.exp(-pred_Ea / (k_B * temp_k))
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        return jsonify({
            "status": "success",
            "formula": formula,
            "space_group": st.get_space_group_info()[0],
            "volume": float(st.lattice.volume),
            "density": float(st.density),
            "ea": float(pred_Ea),
            "conductivity": float(cond),
            "temp": temp_k
        })
        
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(port=5000, debug=False)