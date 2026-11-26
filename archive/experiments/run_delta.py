import sys
import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

k_B = 8.617333262145e-5
TEMP = 298.15

sys.path.insert(0, str(Path('_Archive_Old_Files/Matterverse')))
from feature_pipeline import extract_all_features_from_cif

# Load datasets
obliex_path = Path('datasets/Obliex.csv')
cif_dir = Path('_Archive_Old_Files/Obliex_extracted/all_randomized_cifs')

print("Loading Obliex dataset...")
df = pd.read_csv(obliex_path).dropna(subset=['Ionic conductivity (S cm-1)'])

# Filter out materials with unknown material class
df = df.dropna(subset=['Family']).copy()

base_model_A = joblib.load('final_models/pretrained_models/v5_model2_A.pkl')
req_cols_A = base_model_A.feature_name_
base_models = joblib.load('final_models/pretrained_models/v5_base_models.pkl')
mlp_models = joblib.load('final_models/pretrained_models/v5_mlp_models.pkl')
meta_model_Ea = joblib.load('final_models/pretrained_models/v5_meta_model.pkl')
scaler = StandardScaler()
req_cols_Ea = base_models['lgb'].feature_name_

print(f"Extracting features for {len(df)} CIFs...")
all_features = []
true_conds = []
preds_conds = []
ids = []

for idx, row in df.iterrows():
    cif_id = row['ID']
    cif_file = cif_dir / f"{cif_id}.cif"
    if not cif_file.exists():
        continue
    
    try:
        f_dict = extract_all_features_from_cif(str(cif_file))
    except Exception as e:
        continue
        
    X_new = pd.DataFrame([f_dict])
    
    # Predict A
    for col in req_cols_A:
        if col not in X_new.columns: X_new[col] = 0.0
    X_A_input = X_new[req_cols_A].copy()
    X_A_input.columns = [str(c) for c in X_A_input.columns]
    log10_A = base_model_A.predict(X_A_input)[0]
    A_pred = log10_A if log10_A > 50 else 10 ** log10_A
    
    # Predict Ea
    for col in req_cols_Ea:
        if col not in X_new.columns: X_new[col] = 0.0
    X_Ea = X_new[req_cols_Ea].copy()
    
    n_models = len(base_models) + len(mlp_models)
    base_preds = np.zeros((1, n_models))

    m_idx = 0
    for m in base_models.values():
        try:
            if hasattr(m, 'feature_names_'):
                cols = list(m.feature_names_)
            elif hasattr(m, 'feature_names_in_'):
                cols = list(m.feature_names_in_)
            elif hasattr(m, 'feature_name_'):
                cols = list(m.feature_name_)
            else:
                cols = list(req_cols_Ea)
            for c in cols:
                if c not in X_new.columns:
                    X_new[c] = 0.0
            X_m = X_new[cols].copy()
            X_m.columns = [str(c) for c in X_m.columns]
            base_preds[:, m_idx] = m.predict(X_m)[0]
        except:
            base_preds[:, m_idx] = 0.0
        m_idx += 1

    try:
        qt_transformer = joblib.load('final_models/pretrained_models/v5_quantile_transformer.pkl')
        if hasattr(qt_transformer, 'feature_names_in_'):
            qt_cols = list(qt_transformer.feature_names_in_)
            for c in qt_cols:
                if c not in X_new.columns:
                    X_new[c] = 0.0
            X_for_qt = X_new[qt_cols].copy()
            X_for_qt.columns = [str(c) for c in X_for_qt.columns]
            X_qt = qt_transformer.transform(X_for_qt)
        else:
            X_Ea_qt = X_Ea.copy()
            X_Ea_qt.columns = [str(c) for c in X_Ea_qt.columns]
            X_qt = qt_transformer.transform(X_Ea_qt)
    except Exception:
        X_qt = np.zeros((1, len(req_cols_Ea)))

    for m in mlp_models.values():
        try:
            base_preds[:, m_idx] = m.predict(X_qt)[0]
        except:
            base_preds[:, m_idx] = 0.0
        m_idx += 1

    log_pred_ea = meta_model_Ea.predict(base_preds)[0]
    Ea_pred = np.clip(np.expm1(log_pred_ea) / 10.0, 0.005, 5.0)
    
    # Base prediction
    sigma_pred = A_pred * np.exp(-Ea_pred / (k_B * TEMP))
    
    # Clean value (handle things like '<1E-10')
    val_str = str(row['Ionic conductivity (S cm-1)']).replace('<', '').replace('>', '').strip()
    try:
        val = float(val_str)
        # Skip absurdly low values that might break log
        if val <= 1e-15:
            continue
    except ValueError:
        continue
        
    all_features.append(f_dict)
    true_conds.append(val)
    preds_conds.append(sigma_pred)
    ids.append(cif_id)

print("Calculating Residuals...")
true_conds = np.array(true_conds)
preds_conds = np.array(preds_conds)
# Work in log10 space for residuals to handle large magnitude differences
log_true = np.log10(true_conds + 1e-20)
log_pred = np.log10(preds_conds + 1e-20)
residuals = log_true - log_pred

X_features = pd.DataFrame(all_features)
# Prepare training data - fill NaNs just in case
X_features = X_features.fillna(0)
# Drop non-numeric objects/strings for LGBM to fit
X_features = X_features.select_dtypes(exclude=['object', 'category', 'string'])

# Evaluate Baseline
baseline_mae = mean_absolute_error(log_true, log_pred)
baseline_r2 = r2_score(log_true, log_pred)

print("Training Delta Model (Corrector)...")
corrector = LGBMRegressor(n_estimators=50, random_state=42)
corrector.fit(X_features, residuals)

# Predict residuals (for training set evaluation)
pred_residuals = corrector.predict(X_features)
corrected_log_pred = log_pred + pred_residuals

corrected_mae = mean_absolute_error(log_true, corrected_log_pred)
corrected_r2 = r2_score(log_true, corrected_log_pred)

print("\n--- DELTA LEARNING RESULTS ---")
print(f"Evaluated on {len(ids)} experimental materials from Obliex.")
print(f"Baseline MAE (log10 S/cm) : {baseline_mae:.4f}")
print(f"Baseline R2               : {baseline_r2:.4f}")
print(f"Corrected MAE (log10 S/cm): {corrected_mae:.4f}")
print(f"Corrected R2              : {corrected_r2:.4f}")
print("------------------------------")

# Calculate Detailed Log Error Statistics for Corrected Model
corrected_errors = np.abs(log_true - corrected_log_pred)
mean_log_err = np.mean(corrected_errors)
std_log_err = np.std(corrected_errors)
median_log_err = np.median(corrected_errors)
min_log_err = np.min(corrected_errors)
max_log_err = np.max(corrected_errors)

print("\n--- CORRECTED MODEL LOG ERROR STATS ---")
print(f"Mean Log Error   : {mean_log_err:.4f}")
print(f"Std Log Error    : {std_log_err:.4f}")
print(f"Median Log Error : {median_log_err:.4f}")
print(f"Min Log Error    : {min_log_err:.4f}")
print(f"Max Log Error    : {max_log_err:.4f}")
print("---------------------------------------")

# Save predictions to CSV
df_out = pd.DataFrame({
    'ID': ids,
    'True_Conductivity': true_conds,
    'Base_Pred_Conductivity': preds_conds,
    'Corrected_Pred_Conductivity': 10 ** corrected_log_pred,
    'True_Log_Cond': log_true,
    'Base_Log_Cond': log_pred,
    'Corrected_Log_Cond': corrected_log_pred,
    'Base_Log_Error': np.abs(log_true - log_pred),
    'Corrected_Log_Error': corrected_errors
})

out_csv = 'datasets/obliex_v6_final_predictions.csv'
df_out.to_csv(out_csv, index=False)
print(f"\nSaved detailed predictions to {out_csv}")

model_path = 'final_models/pretrained_models/v6_corrector_model.pkl'
joblib.dump(corrector, model_path)
print(f"Saved Delta Corrector Model to {model_path}")
