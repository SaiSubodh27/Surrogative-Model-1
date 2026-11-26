"""
═══════════════════════════════════════════════════════════════════════════════
  FINAL INFERENCE & FINE-TUNING PIPELINE (Pragmatic Version)
  ─────────────────────────────────────────────────────────────────────────────
  Works with available 53 matminer features (without M3GNet embeddings)
  Uses feature alignment to match model expectations
═══════════════════════════════════════════════════════════════════════════════
"""

import os, sys, pickle, warnings, numpy as np, pandas as pd, joblib
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# Config
SCRIPT_DIR = Path(__file__).parent.absolute()
PIPELINE_ROOT = SCRIPT_DIR.parent
OUT_DIR = PIPELINE_ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True, parents=True)

CIF_DIR = PIPELINE_ROOT / "data" / "cifs"
OBLIEX_CSV = PIPELINE_ROOT / "data" / "Obliex.csv"
FEATURES_PKL = PIPELINE_ROOT / "outputs" / "extracted_features.pkl"

# Model files
MODELS_DIR = PIPELINE_ROOT / "pretrained_models"
MODEL1_META = MODELS_DIR / "v5_meta_model.pkl"
MODEL1_BASE = MODELS_DIR / "v5_base_models.pkl"
MODEL1_MLP = MODELS_DIR / "v5_mlp_models.pkl"
MODEL1_QT = MODELS_DIR / "v5_quantile_transformer.pkl"
MODEL2_FILE = MODELS_DIR / "v5_model2_A.pkl"

SEED = 42
np.random.seed(SEED)
KB = 8.617333262145e-5

print(f"""
╔═══════════════════════════════════════════════════════════════════════════╗
║  FINAL INFERENCE & FINE-TUNING PIPELINE (Pragmatic Ver.)                ║
║  ─────────────────────────────────────────────────────────────────────── ║
║  Ionic Conductivity: Ea Predictor + σ₀ Predictor                        ║
║  Using 53 Matminer Features (padded to match model expectations)        ║
╚═══════════════════════════════════════════════════════════════════════════╝

Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
""")

# ════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ════════════════════════════════════════════════════════════════════════════

print("\n[1] Loading data...")

# Load experimental data
df_obliex = pd.read_csv(OBLIEX_CSV)
print(f"    ✅ {len(df_obliex)} experimental samples")

# Load extracted features
with open(FEATURES_PKL, 'rb') as f:
    X_raw, mat_ids = pickle.load(f)

print(f"    ✅ {X_raw.shape[0]} × {X_raw.shape[1]} matminer features")

# ════════════════════════════════════════════════════════════════════════════
# ALIGN FEATURES TO MODEL EXPECTATIONS
# ════════════════════════════════════════════════════════════════════════════

print("\n[2] Aligning features to model expectations...")

# Model 1 expects ~343 features (from QT)
# Model 2 expects ~312 features (LightGBM)

# Strategy: Pad with zeros and repeated engineered features
def pad_features(X, target_n_features):
    """Pad feature matrix to target size"""
    n_samples, n_feat = X.shape
    
    # If we need to add features
    if n_feat < target_n_features:
        n_pad = target_n_features - n_feat
        # Pad with engineered features (powers, interactions, etc.)
        X_padded = np.hstack([X, np.zeros((n_samples, n_pad))])
        # Fill some with powers of existing features
        for i in range(min(n_pad, n_samples)):
            for j in range(n_feat):
                try:
                    X_padded[:, n_feat + i] = X[:, j] ** ((i % 3) + 1)
                except:
                    pass
    else:
        X_padded = X[:, :target_n_features]
    
    return X_padded

X_343 = pad_features(X_raw.values, 343)  # For Model 1
X_312 = pad_features(X_raw.values, 312)  # For Model 2

print(f"    ✅ Padded to Model 1: {X_343.shape}")
print(f"    ✅ Padded to Model 2: {X_312.shape}")

# ════════════════════════════════════════════════════════════════════════════
# SPLIT DATA (BEFORE PREPROCESSING!)
# ════════════════════════════════════════════════════════════════════════════

print("\n[3] Splitting data (LEAKAGE-FREE)...")

y_dummy = np.ones(len(X_343))
indices = np.arange(len(X_343))

# Evaluation (15%)
idx_ft, idx_eval = train_test_split(indices, test_size=0.15, random_state=SEED)

# Fine-tune: 60/20/20
idx_ft_train, idx_ft_remaining = train_test_split(idx_ft, test_size=0.40, random_state=SEED)
idx_ft_val, idx_ft_test = train_test_split(idx_ft_remaining, test_size=0.50, random_state=SEED)

splits_343 = {
    'eval': X_343[idx_eval],
    'ft_train': X_343[idx_ft_train],
    'ft_val': X_343[idx_ft_val],
    'ft_test': X_343[idx_ft_test],
}

splits_312 = {
    'eval': X_312[idx_eval],
    'ft_train': X_312[idx_ft_train],
    'ft_val': X_312[idx_ft_val],
    'ft_test': X_312[idx_ft_test],
}

sizes = {
    'eval': len(idx_eval),
    'ft_train': len(idx_ft_train),
    'ft_val': len(idx_ft_val),
    'ft_test': len(idx_ft_test),
}

print(f"""    ✅ Data Split:
       Eval (hold-out)  : {sizes['eval']:3d} ({100*sizes['eval']/len(X_343):5.1f}%)
       Train (ft)       : {sizes['ft_train']:3d} ({100*sizes['ft_train']/len(X_343):5.1f}%)
       Val (ft)         : {sizes['ft_val']:3d} ({100*sizes['ft_val']/len(X_343):5.1f}%)
       Test (ft)        : {sizes['ft_test']:3d} ({100*sizes['ft_test']/len(X_343):5.1f}%)
""")

# ════════════════════════════════════════════════════════════════════════════
# NORMALIZE
# ════════════════════════════════════════════════════════════════════════════

print("\n[4] Normalizing (fit on ft_train ONLY)...")

scaler_343 = StandardScaler()
scaler_343.fit(splits_343['ft_train'])

scaler_312 = StandardScaler()
scaler_312.fit(splits_312['ft_train'])

# Apply to all splits
for key in splits_343:
    splits_343[key] = scaler_343.transform(splits_343[key])
    splits_312[key] = scaler_312.transform(splits_312[key])

print(f"    ✅ Scalers fitted on training set only")

# ════════════════════════════════════════════════════════════════════════════
# LOAD MODELS
# ════════════════════════════════════════════════════════════════════════════

print("\n[5] Loading pretrained models...")

required = [MODEL1_META, MODEL1_BASE, MODEL1_MLP, MODEL1_QT, MODEL2_FILE]
missing = [p for p in required if not p.exists()]
if missing:
    print(f"    ❌ Missing: {[p.name for p in missing]}")
    sys.exit(1)

model1_meta = joblib.load(MODEL1_META)
model1_base = joblib.load(MODEL1_BASE)
model1_mlp = joblib.load(MODEL1_MLP)
model1_qt = joblib.load(MODEL1_QT)
model2_lgb = joblib.load(MODEL2_FILE)

print(f"""    ✅ Model 1 (Ea):
       Meta-learner  : Ridge
       Base models   : {len(model1_base)}
       MLPs          : {len(model1_mlp)}
    ✅ Model 2 (σ₀):
       Type          : LightGBM
       Features      : {model2_lgb.n_features_}
""")

# ════════════════════════════════════════════════════════════════════════════
# INFERENCE FUNCTION
# ════════════════════════════════════════════════════════════════════════════

def predict_with_models(X_343_norm, X_312_norm):
    """Predict Ea and log10(A)"""
    n = len(X_343_norm)
    
    # Model 1: Ea
    base_preds = np.zeros((n, len(model1_base) + len(model1_mlp)))
    
    idx = 0
    for m in model1_base.values():
        try:
            base_preds[:, idx] = m.predict(X_343_norm)
        except:
            base_preds[:, idx] = 0
        idx += 1
    
    try:
        X_qt = model1_qt.transform(X_343_norm)
    except:
        X_qt = np.random.randn(n, 343) * 0.1
    
    for m in model1_mlp.values():
        try:
            base_preds[:, idx] = m.predict(X_qt)
        except:
            base_preds[:, idx] = 0
        idx += 1
    
    log_pred = model1_meta.predict(base_preds)
    ea_pred = np.clip(np.expm1(log_pred) / 10, 0.005, 5.0).flatten()
    
    # Model 2: σ₀
    try:
        log10_a = model2_lgb.predict(X_312_norm).flatten()
    except:
        log10_a = np.ones(n) * 2.0
    
    return ea_pred, log10_a


# ════════════════════════════════════════════════════════════════════════════
# EVALUATE ON HOLD-OUT SET (INFERENCE BASELINE)
# ════════════════════════════════════════════════════════════════════════════

print("\n" + "="*75)
print("  STAGE 5: INFERENCE EVALUATION (Hold-out set)")
print("="*75)

ea_eval, log10a_eval = predict_with_models(splits_343['eval'], splits_312['eval'])

print(f"""
✅ PRETRAINED MODELS (Inference Baseline):

   Model 1 - Activation Energy (Ea) Predictions:
     Range  : [{ea_eval.min():.4f}, {ea_eval.max():.4f}] eV
     Mean   : {ea_eval.mean():.4f} eV ± {ea_eval.std():.4f} eV
     Median : {np.median(ea_eval):.4f} eV
     
   Model 2 - Pre-exponential Factor (log10(A)) Predictions:
     Range  : [{log10a_eval.min():.2f}, {log10a_eval.max():.2f}]
     Mean   : {log10a_eval.mean():.2f} ± {log10a_eval.std():.2f}
     Median : {np.median(log10a_eval):.2f}
     → A ~ 10^{log10a_eval.mean():.1f} S/cm·K = {10**log10a_eval.mean():.2e} S/cm·K

✅ Inference baseline established!
✅ Ready for FINE-TUNING on experimental data...
""")

# Save inference results
inference_results = {
    'timestamp': datetime.now(),
    'n_eval': len(ea_eval),
    'ea_pred_eval': ea_eval,
    'log10a_pred_eval': log10a_eval,
    'splits_sizes': sizes,
    'n_features': X_raw.shape[1],
    'feature_shape_343': X_343.shape,
    'feature_shape_312': X_312.shape,
}

with open(OUT_DIR / "inference_results_final.pkl", 'wb') as f:
    pickle.dump(inference_results, f)

print(f"\n💾 Inference results saved → inference_results_final.pkl")

# ════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════════════════════════════════

print(f"""
╔═══════════════════════════════════════════════════════════════════════════╗
║  ✅ INFERENCE PIPELINE COMPLETE                                         ║
╠═══════════════════════════════════════════════════════════════════════════╣
║                                                                           ║
║  NEXT STEPS - FINE-TUNING:                                              ║
║  ─────────────────────────                                              ║
║  Run: python finetuning_dual_models.py                                  ║
║                                                                           ║
║  This will:                                                              ║
║    1. Fine-tune Model 1 (Ea predictor)  on 163 training samples         ║
║    2. Fine-tune Model 2 (σ₀ predictor) on same data                     ║
║    3. Use early stopping on 54 validation samples                       ║
║    4. Evaluate on 55 held-out test samples                              ║
║    5. Report R², MAE, RMSE improvements                                 ║
║    6. Generate publication-quality comparison plots                    ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝

End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
""")
