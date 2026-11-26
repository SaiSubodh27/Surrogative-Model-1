# ⚖️ IonCast Patent Traceability Map

This document maps patent-relevant technical claims to their implementation in the IonCast codebase. Every claim is individually evaluated with an explicit traceability status.

> [!IMPORTANT]
> **Traceability Methodology**: Only claims that can be verified directly from available source files are marked as `IMPLEMENTED`. Claims that plausibly correspond to code but cannot be confirmed line-by-line are marked `PARTIALLY VERIFIED`. Claims where no corresponding executable code was found are marked `NOT VERIFIED FROM AVAILABLE PROJECT FILES`.
>
> This document does **NOT** constitute legal opinion on patent coverage. It is a technical evidence map only.

---

## Claim Mapping Legend

| Status | Meaning |
|--------|---------|
| ✅ IMPLEMENTED | Verified in executable source code with file + line reference |
| ⚠️ PARTIALLY VERIFIED | Structural match but complete implementation not fully traced |
| ❌ NOT VERIFIED | No executable code found in available project files |

---

## Claim Group A: Surrogate Model for Ionic Transport

### Claim A1: Machine learning surrogate model predicting ionic conductivity from crystal structure descriptors

**Status**: ✅ IMPLEMENTED

**Technical Requirement**: System takes crystallographic structure (CIF format) or compositional features as input and outputs ionic conductivity prediction without requiring MD simulation.

**Code Mapping**:
| Component | File | Lines | Description |
|-----------|------|-------|-------------|
| CIF parsing | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` | 231–272 | `pymatgen.core.Structure.from_file()` + matminer extraction |
| Feature extraction | `03_feature_engineering/Feature_Extraction_343.py` | 258–389 | `SSEFeatureExtractor.extract_from_composition()` |
| Model inference | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` | 330–349 | `predict_ea_and_A()` function |
| Arrhenius physics | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` | 138–144 | `arrhenius_sigma()` and `arrhenius_log10()` |
| Conductivity output | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` | 375–388 | Temperature sweep with best-match selection |

---

### Claim A2: Dual-model decomposition — separate prediction of Ea and pre-exponential factor A

**Status**: ✅ IMPLEMENTED

**Technical Requirement**: System separately predicts the Arrhenius parameters (activation energy Ea and pre-exponential factor A) rather than predicting conductivity directly, enabling physics-consistent temperature extrapolation.

**Code Mapping**:
| Component | File | Lines | Description |
|-----------|------|-------|-------------|
| Model 1 (Ea) | `obliex_model_comparison_cpu.py` | 330–343 | Stacked ensemble → `barrier_pred` in eV |
| Model 2 (A) | `obliex_model_comparison_cpu.py` | 345–347 | LightGBM → `log10_A_pred` |
| Physics assembly | `obliex_model_comparison_cpu.py` | 376–378 | `log10_sig = log10_A_i - log10(T) - Ea_i / (ln10 * kB * T)` |

---

### Claim A3: Stacked ensemble architecture for Ea prediction

**Status**: ✅ IMPLEMENTED

**Technical Requirement**: Model 1 uses a stacked ensemble (multiple base models + meta-learner) for improved Ea accuracy.

**Code Mapping**:
| Component | File | Lines | Description |
|-----------|------|-------|-------------|
| Base model loop | `obliex_model_comparison_cpu.py` | 336–340 | Iterates over `base_models.values()` + `mlp_models.values()` |
| Meta-regressor | `obliex_model_comparison_cpu.py` | 342 | `meta.predict(full_base)` |
| Model files | `11_models_and_artifacts/trained_models/` | — | `v5_base_models.pkl`, `v5_mlp_models.pkl`, `v5_meta_model.pkl` |

---

## Claim Group B: Feature Engineering

### Claim B1: Compositional feature extraction from chemical formula

**Status**: ✅ IMPLEMENTED

**Code Mapping**:
| Component | File | Lines | Description |
|-----------|------|-------|-------------|
| Formula parser | `Feature_Extraction_343.py` | 391–405 | `_parse_formula()` using regex `([A-Z][a-z]?)(\d*)` |
| Elemental DB | `Feature_Extraction_343.py` | 30–72 | `ElementalDatabase` — 30 elements with 7 properties each |
| Feature computation | `Feature_Extraction_343.py` | 285–388 | `extract_from_composition()` computes 343 values |

---

### Claim B2: 343-dimensional feature vector

**Status**: ✅ IMPLEMENTED

**Code Mapping**:
- `Feature_Extraction_343.py` line 256: `return features[:343]`
- `inference_final.py` line 99: `X_343 = pad_features(X_raw.values, 343)`
- `obliex_model_comparison_cpu.py` line 331: `expected_343 = qt.feature_names_in_`

---

### Claim B3: Structural features from CIF parsed by pymatgen

**Status**: ✅ IMPLEMENTED

**Code Mapping**:
| Component | File | Lines | Description |
|-----------|------|-------|-------------|
| CIF loading | `obliex_model_comparison_cpu.py` | 240 | `Structure.from_file(str(cif_path))` |
| Composition | `obliex_model_comparison_cpu.py` | 241 | `comp = structure.composition` |
| Density features | `obliex_model_comparison_cpu.py` | 257–258 | `DensityFeatures().featurize(structure)` |
| Lattice extraction | `obliex_model_comparison_cpu.py` | 261–264 | `structure.lattice.a`, `.volume`, `vol_per_atom` |

---

### Claim B4: Graph neural network (M3GNet) embeddings for structural encoding

**Status**: ⚠️ PARTIALLY VERIFIED

**Technical Requirement**: Use of graph neural network M3GNet for structural embedding.

**Code Mapping**:
| Component | File | Lines | Description |
|-----------|------|-------|-------------|
| M3GNet loading | `obliex_model_comparison_cpu.py` | 195–212 | `load_m3gnet_cpu()` — loads "M3GNet-MP-2021.2.8-PES" via matgl |
| M3GNet embedding | `obliex_model_comparison_cpu.py` | 171–193 | `get_m3gnet_embedding()` — mean-pools node features to 64-dim vector |
| Fallback | `obliex_model_comparison_cpu.py` | 192 | `return np.zeros(64)` if M3GNet unavailable |

**Partial Note**: M3GNet embedding is conditional (`if use_m3g`). When DGL/matgl are unavailable, zero vectors are substituted. The trained models may have been trained with or without M3GNet embeddings depending on the run configuration.

---

## Claim Group C: Physical Law Integration

### Claim C1: Arrhenius equation for temperature-dependent conductivity

**Status**: ✅ IMPLEMENTED

**Verified**: See `FORMULA_REFERENCE.md` Section 1 for exact code mapping.

---

### Claim C2: Temperature sweep from 300K to 750K

**Status**: ✅ IMPLEMENTED

**Code**: `obliex_model_comparison_cpu.py` line 354:
```python
TEMP_RANGE = list(range(300, 775, 25))
```

---

### Claim C3: Best-match temperature selection strategy

**Status**: ✅ IMPLEMENTED

**Code**: `obliex_model_comparison_cpu.py` lines 383–388. See `FORMULA_REFERENCE.md` Section 4.

---

## Claim Group D: Candidate Ranking

### Claim D1: Multi-objective ranking using HES, DRF, TEF, TFI composite scores

**Status**: ❌ NOT VERIFIED FROM AVAILABLE PROJECT FILES

**Note**: The metric names appear in documentation (`REPRODUCIBILITY.md`, `CHANGELOG.md`, `DATA_DICTIONARY.md`) and feature names (`selected_features.json` contains `TEF_raw`, `TFI_softness`, etc.). However, no Python function implementing the **final ranking computation** of HES, DRF, TEF, TFI scores was found in the available source files.

**Evidence found**:
- `selected_features.json`: Contains `TEF_einstein_proxy`, `TEF_gruneisen`, `TEF_raw`, `TEF_x_KG`, `TEF_x_rho`, `TFI_over_TEF`, `TFI_softness`, `TFI_x_KG`, `TFI_x_vol`, `debye_x_TFI` — these are used as **input features** to models, not output ranking scores.
- `pipeline_outputs_v6/features_combined_final.csv` likely contains computed TEF/TFI values but was not inspected (14.9 MB file).

---

## Claim Group E: Data Leakage Prevention

### Claim E1: Zero-leakage normalization — scaler fitted only on training data

**Status**: ✅ IMPLEMENTED

**Code**: `inference_final.py` lines 153–166. See `MODEL_DICTIONARY.md` "Data Leakage Prevention" section.

---

## Claim Group F: Domain Adaptation

### Claim F1: Residual corrector for computational-to-experimental domain adaptation

**Status**: ⚠️ PARTIALLY VERIFIED

**Evidence**: `v6_corrector_model.pkl` exists (64 KB). The CHANGELOG documents: *"Residual Error Corrector: Added domain adaptation model to correct systematic prediction shifts when moving from computational DFT data to real experimental solid-state electrolytes."* However, no executable loading code for this specific file was found in inspected scripts.

---

## Traceability Gap Summary

| Gap | Description | Risk |
|-----|-------------|------|
| GAP-1 | v6 corrector model inference code not found | Medium |
| GAP-2 | HES/DRF/TEF/TFI Python ranking implementation not found | High |
| GAP-3 | Pathway A (343-feature) vs Pathway B (matminer+pad) equivalence not verified | High |
| GAP-4 | Training conditions (M3GNet on/off) for stored model files unknown | Medium |
| GAP-5 | Exact 9,956 training sample selection and split random seed not confirmed in code | Low |
