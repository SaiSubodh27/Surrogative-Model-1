# 🔢 IonCast Feature Dimension Trace — 343 Feature Vector Construction

This document traces the exact origin and composition of the 343-feature vector used in the IonCast dual-model inference pipeline.

> [!IMPORTANT]
> **CRITICAL TRACEABILITY GAP — TWO DISTINCT FEATURE PATHWAYS**
>
> The IonCast project contains **two separate, non-equivalent feature extraction pipelines** that both produce a 343-dimensional input vector. These pathways are **not interchangeable** and must be understood independently:
>
> - **Pathway A** (Composition-Based): `Feature_Extraction_343.py` → `SSEFeatureExtractor` — extracts from chemical formula string only, using a hardcoded 30-element database. Used in the v5 training pipeline.
> - **Pathway B** (Production CIF-Based): `obliex_model_comparison_cpu.py` — extracts ~53 real structural features via `pymatgen + matminer`, then **pads to 343 with zeros and polynomial powers** of existing features. Used in the Obliex benchmark and production inference.
>
> These pathways may produce significantly different feature values for the same material. This discrepancy is explicitly documented here and constitutes the most important traceability limitation in the current IonCast implementation.

---

## Pathway A: Composition-Based (Feature_Extraction_343.py)

### Source
- **File**: `03_feature_engineering/Feature_Extraction_343.py`
- **Class**: `SSEFeatureExtractor`
- **Method**: `_generate_feature_names()` (lines 85–256) and `extract_from_composition()` (lines 258–389)

### Feature Family Breakdown

```
343-Dimensional Feature Vector (Pathway A)
─────────────────────────────────────────
Family 1: Basic Composition            → Features F001–F020   (20 features)
Family 2: Ionization & EA             → Features F021–F040   (20 features)
Family 3: Atomic Num & Period Stats   → Features F041–F055   (15 features)
Family 4: Pairwise Interactions       → Features F056–F115   (60 features)
Family 5: Binding & Stability Est.    → Features F116–F140   (25 features)
Family 6: Symmetry & Structural Est.  → Features F141–F170   (30 features)
Family 7: Electronic Structure Est.   → Features F171–F210   (40 features)
Family 8: Transport & Diffusion Est.  → Features F211–F250   (40 features)
Family 9: Mechanical & Thermo Est.    → Features F251–F280   (30 features)
Family 10: Stability & Compat. Est.   → Features F281–F313   (33 features)
──────────────────────────────────────────────────────────────
Subtotal (explicitly named)                                   313
Overflow / defaults (F314–F343)                                30
──────────────────────────────────────────────────────────────
TOTAL                                                         343
```

### Truncation Mechanism
**Code** (`Feature_Extraction_343.py`, line 256):
```python
return features[:343]  # Ensure exactly 343 features
```

### Feature Names Generation
**Code** (`Feature_Extraction_343.py`, lines 85–256): The `_generate_feature_names()` method constructs a Python list by calling `.extend()` for each family. The final list is truncated to exactly 343 names.

### Calculation Status by Family

| Family | Count | Directly Calculated | Uses Defaults |
|--------|-------|-------------------|---------------|
| 1. Basic Composition | 20 | ✅ Yes (from formula + ElementalDB) | No |
| 2. Ionization & EA | 20 | ✅ Yes | No |
| 3. Atomic Num & Period | 15 | ✅ Yes | No |
| 4. Pairwise Interactions | 60 | ✅ Yes (pairs from formula) | Padded if <20 pairs |
| 5. Binding & Stability | 25 | ⚠️ Partially | Fallback `_estimate_feature()` |
| 6. Symmetry & Structural | 30 | ❌ Mostly defaults | Default values (e.g. a=5.0 Å) |
| 7. Electronic Structure | 40 | ❌ Mostly defaults | Default band_gap=3.5 eV |
| 8. Transport & Diffusion | 40 | ❌ Mostly defaults | Default 0.0 |
| 9. Mechanical & Thermo | 30 | ❌ Mostly defaults | Default K=80 GPa, ν=0.25 |
| 10. Stability & Compat. | 33 | ❌ Mostly defaults | Default Ef=-2.0 eV |

---

## Pathway B: Production CIF + Matminer (obliex_model_comparison_cpu.py)

### Source
- **File**: `10_benchmarks/cpu/obliex_model_comparison_cpu.py`
- **Function**: `build_featurizers()` (lines 217–229), `extract_features_for_id()` (lines 231–272), `extract_all_features()` (lines 274–299)

### Real Features Extracted (~53 features)

```
CIF File → pymatgen.core.Structure.from_file() (line 240)
                    │
         ┌──────────┴──────────────────────────────────┐
         │                                             │
         ▼                                             ▼
   Composition object                          Structure object
         │                                             │
   ┌─────┼─────────────────┐            ┌─────────────┼──────────┐
   │     │                 │            │             │          │
   ▼     ▼                 ▼            ▼             ▼          ▼
Stoich. ElementProperty  ValenceOrb  DensityFeats GlobalSym  Lattice
(~4 f) (MAGPIE, ~120→  (~10 f)    (~3 f)       (~2 f)    (a,vol,
        filtered to mean/                                   vol/atom)
        range/std_dev ~30 f)

Total real features: ~50–60 (varies by CIF content)
```

### Feature Groups in Pathway B

| Prefix | Source featurizer | Approximate count |
|--------|-----------------|------------------|
| `stoich_*` | `Stoichiometry()` | ~4 |
| `ep_*` | `ElementProperty.from_preset("magpie")` filtered | ~30 |
| `dens_*` | `DensityFeatures()` | ~3 |
| `lat_a`, `lat_vol`, `vol_per_atom` | `structure.lattice` | 3 |
| `m3g_000`–`m3g_063` | M3GNet graph embedding (if available) | 64 |

### Padding Strategy
**Code** (`inference_final.py`, lines 78–100):
```python
def pad_features(X, target_n_features):
    """Pad feature matrix to target size"""
    n_samples, n_feat = X.shape
    if n_feat < target_n_features:
        n_pad = target_n_features - n_feat
        X_padded = np.hstack([X, np.zeros((n_samples, n_pad))])
        # Fill some with powers of existing features
        for i in range(min(n_pad, n_samples)):
            for j in range(n_feat):
                X_padded[:, n_feat + i] = X[:, j] ** ((i % 3) + 1)
    else:
        X_padded = X[:, :target_n_features]
    return X_padded

X_343 = pad_features(X_raw.values, 343)  # For Model 1
X_312 = pad_features(X_raw.values, 312)  # For Model 2
```

> [!WARNING]
> Features F54–F343 in Pathway B are **polynomial transformations of the real features** (powers 1, 2, 3 cycling), not physically meaningful features. This padding strategy was used to match the model's expected input dimension but may not be the optimal approach.

---

## The Alignment Gap

In the production pipeline (`obliex_model_comparison_cpu.py`), the model's expected feature names are retrieved from the fitted `QuantileTransformer`:
```python
expected_343 = qt.feature_names_in_          # Names from training
X_343 = X_all.reindex(columns=expected_343, fill_value=0)  # Fill missing with 0
```

This means **unmatched features (not in the matminer extraction) are filled with 0**, which is functionally equivalent to the padding strategy but uses named column alignment rather than positional padding.

---

## v5 Feature Cache

The file `datasets/v5_300plus_features_cache.csv` (12 MB) and `pipeline_outputs_v6/features_combined_final.csv` (15 MB) contain pre-computed feature matrices. These represent **the actual feature vectors used during model training**, and should be considered the ground truth for feature content.

The 47 features in `pipeline_outputs_v6/selected_features.json` represent **the v6 production-selected subset** after feature importance filtering.

---

## Summary: Feature Count Reconciliation

| Version | Input Features | Target | Padding |
|---------|---------------|--------|---------|
| v4 (training) | 53 matminer | Original | None |
| v5 (production) | 343 (SSEFeatureExtractor or padded matminer) | 343 | Polynomial powers |
| v6 (refined) | 47 selected from pipeline_outputs_v6 | 47 | None |
| Production Model 1 | 343 (aligned to `qt.feature_names_in_`) | 343 | `fill_value=0` |
| Production Model 2 | 312 (aligned to `model_A.feature_name_`) | 312 | `fill_value=0` |
