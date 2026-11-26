# 🤖 IonCast Model Dictionary — Dual-Model Architecture Specification

> **Source Files**: `11_models_and_artifacts/trained_models/` (6 `.pkl` files)  
> **Primary Inference Script**: `10_benchmarks/cpu/obliex_model_comparison_cpu.py`  
> **Secondary Inference Script**: `10_benchmarks/cpu/inference_final.py`

---

## Architecture Overview

```
343-Feature Vector (from CIF + matminer extraction)
         │
         ├──────────────────────────────────────────────┐
         │                                              │
         ▼                                              ▼
  QuantileTransformer                          StandardScaler
  (v5_quantile_transformer.pkl)                (fit on train split)
         │                                              │
         ▼                                              ▼
  7 MLP Sub-models                           7 Base ML Models
  (v5_mlp_models.pkl)                        (v5_base_models.pkl)
         │                                              │
         └──────────────┬───────────────────────────────┘
                        │
                        ▼
               Ridge Meta-Regressor
               (v5_meta_model.pkl)
                        │
                        ▼
              log_pred → np.clip(np.expm1(log_pred) / 10, 0.005, 5.0)
                        │
                        ▼
                  Ea [eV]  (Model 1 Output)

312-Feature Vector (reindexed from full feature matrix)
         │
         ▼
   LightGBM Regressor
   (v5_model2_A.pkl)
         │
         ▼
   log10_A [dimensionless]
         │
         ▼
   A = 10^log10_A [S·K/cm]  (Model 2 Output)
```

---

## Model 1: Stacked Ensemble — Activation Energy (Ea)

### Purpose
Predicts the **activation energy barrier** $E_a$ [eV] for lithium-ion hopping through a solid electrolyte crystal structure.

### Architecture
| Component | Type | File | Size |
|-----------|------|------|------|
| Base Models (×7) | RandomForest, ExtraTrees, GradientBoosting, XGBoost, LightGBM, CatBoost, Ridge | `v5_base_models.pkl` | 254 MB |
| MLP Sub-models (×N) | Multi-layer Perceptrons via QuantileTransformed features | `v5_mlp_models.pkl` | 13 MB |
| QuantileTransformer | Normalizes 343 features to uniform distribution | `v5_quantile_transformer.pkl` | 1.3 MB |
| Meta-Regressor | Ridge regression blending all base + MLP predictions | `v5_meta_model.pkl` | <1 KB |

### Input Specification
- **Feature count**: 343 (aligned via `qt.feature_names_in_` in production; padded via `pad_features()` in inference_final.py)
- **Normalization**: `QuantileTransformer` applied to MLP sub-models; `StandardScaler` for base tree models
- **Feature source** (production): matminer MAGPIE ElementProperty + Stoichiometry + DensityFeatures + GlobalSymmetryFeatures → padded to 343

### Output Specification
- **Raw meta output**: `log_pred` = log1p-encoded barrier × 10 (internal scale)
- **Final Ea**: `np.clip(np.expm1(log_pred) / 10, 0.005, 5.0)` [eV]
- **Valid range**: 0.005 eV to 5.0 eV (physical bound enforced by `np.clip`)
- **Code location**: `obliex_model_comparison_cpu.py` lines 342–343

### Loading Code (verified from source)
```python
import joblib
meta        = joblib.load("v5_meta_model.pkl")
base_models = joblib.load("v5_base_models.pkl")   # dict of models
mlp_models  = joblib.load("v5_mlp_models.pkl")    # dict of models
qt          = joblib.load("v5_quantile_transformer.pkl")
```

### Inference Code (verified from obliex_model_comparison_cpu.py lines 330–343)
```python
expected_343 = qt.feature_names_in_
X_343 = X_all.reindex(columns=expected_343, fill_value=0)
X_qt  = qt.transform(X_343)

n = len(X_343)
full_base = np.zeros((n, len(base_models) + len(mlp_models)))
for j, m in enumerate(base_models.values()):
    full_base[:, j] = m.predict(X_343)
for j, m in enumerate(mlp_models.values()):
    full_base[:, len(base_models) + j] = m.predict(X_qt)

log_pred     = meta.predict(full_base)
barrier_pred = np.clip((np.expm1(log_pred)) / 10, 0.005, 5.0)
```

---

## Model 2: LightGBM — Pre-Exponential Factor (A / σ₀)

### Purpose
Predicts the **pre-exponential (attempt frequency) factor** $\log_{10}(A)$ [log₁₀(S·K/cm)], which represents the entropy-weighted ion mobility channel capacity at infinite temperature.

### Architecture
| Component | Type | File | Size |
|-----------|------|------|------|
| LightGBM Regressor | Gradient boosted trees | `v5_model2_A.pkl` | 2.4 MB |

### Input Specification
- **Feature count**: 312 (queried via `model_A.feature_name_`)
- **Feature alignment**: `X_all.reindex(columns=expected_312, fill_value=0)`
- **Code location**: `obliex_model_comparison_cpu.py` lines 345–347

### Output Specification
- **Raw output**: `log10_A` [dimensionless log₁₀ scale]
- **Converted A**: `A = 10^log10_A` [S·K/cm]
- **Typical range**: `A ~ 10² to 10⁵ S·K/cm` for solid electrolytes

### Loading Code (verified from source)
```python
model_A = joblib.load("v5_model2_A.pkl")
```

### Inference Code (verified from obliex_model_comparison_cpu.py lines 345–347)
```python
expected_312 = model_A.feature_name_
X_312        = X_all.reindex(columns=expected_312, fill_value=0)
log10_A_pred = model_A.predict(X_312)
```

---

## Model 6: Residual Error Corrector (v6 Domain Adaptation)

### Purpose
Corrects systematic prediction bias when applying the v5 models (trained on computational DFT materials) to real experimental Obliex solid-state electrolytes.

### Architecture
| Component | Type | File | Size |
|-----------|------|------|------|
| Corrector | NOT VERIFIED FROM AVAILABLE PROJECT FILES — model type/architecture unknown from loaded pkl | `v6_corrector_model.pkl` | 64 KB |

> [!WARNING]
> The exact architecture and application logic of `v6_corrector_model.pkl` could **NOT** be verified from the available source files. The file exists (64 KB) but no inference code loading this specific file was found in the inspected scripts. This is a **TRACEABILITY GAP** requiring investigation.

---

## Data Leakage Prevention

From `inference_final.py` lines 153–166 (verified):

```python
# Scalers fitted ONLY on fine-tuning training split, NEVER on evaluation set
scaler_343 = StandardScaler()
scaler_343.fit(splits_343['ft_train'])   # ← fit on TRAIN split only

scaler_312 = StandardScaler()
scaler_312.fit(splits_312['ft_train'])   # ← fit on TRAIN split only

# Apply (transform only) to all splits including evaluation
for key in splits_343:
    splits_343[key] = scaler_343.transform(splits_343[key])
    splits_312[key] = scaler_312.transform(splits_312[key])
```

The `QuantileTransformer` (`v5_quantile_transformer.pkl`) was fitted during v5 training on the `lithium_dataset_full_cleaned.csv` training split (9,956 materials) and is applied as a fixed transformer during inference — **never re-fitted on evaluation data**.

---

## Training Dataset Provenance

| Model | Training Dataset | Records | Source |
|-------|----------------|---------|--------|
| v5 base models (Ea) | `lithium_dataset_full_cleaned.csv` | 9,956 | Materials Project DFT calculations |
| v5 LightGBM (A) | `lithium_dataset_full_cleaned.csv` | 9,956 | Materials Project DFT calculations |
| v6 corrector | NOT VERIFIED FROM AVAILABLE PROJECT FILES | Unknown | — |

---

## Model File Inventory

All files located in `11_models_and_artifacts/trained_models/`:

| File | Role | Size | Loader |
|------|------|------|--------|
| `v5_base_models.pkl` | 7 base regressors for Ea | 254 MB | `joblib.load()` |
| `v5_mlp_models.pkl` | MLP sub-models for Ea | 13 MB | `joblib.load()` |
| `v5_quantile_transformer.pkl` | Feature transformer for MLP input | 1.3 MB | `joblib.load()` |
| `v5_meta_model.pkl` | Ridge meta-regressor | <1 KB | `joblib.load()` |
| `v5_model2_A.pkl` | LightGBM for log10(A) | 2.4 MB | `joblib.load()` |
| `v6_corrector_model.pkl` | Domain shift corrector | 64 KB | `joblib.load()` |
