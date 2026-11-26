# 🗺️ IonCast Project Map — CIF to Ranked Candidate

This document provides a complete flow diagram from raw input to final ranked output, with file and function annotations for every transformation step.

---

## High-Level Architecture Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│  INPUT                                                                  │
│  ├── CIF files (01_raw_data/cif/*.cif)                                  │
│  └── Chemical formula strings (e.g., "LiZrF6")                         │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PARSING                                                                │
│  File: 10_benchmarks/cpu/obliex_model_comparison_cpu.py                │
│  Function: extract_features_for_id()  [lines 231–272]                  │
│  Library: pymatgen.core.Structure.from_file()  [line 240]              │
│  Extracts: formula, composition, density, lattice, symmetry            │
│  Doc: 02_data_processing/parsing/CIF_PARSING.md                       │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  VALIDATION                                                             │
│  File: obliex_model_comparison_cpu.py  [lines 283–298]                 │
│  Function: extract_all_features()                                       │
│  Operations:                                                            │
│    - try/except per-material CIF parsing failure                        │
│    - NaN fill: fillna(X.median())  [line 297]                          │
│    - Select numeric columns only                                        │
│    - Drop all-NaN columns                                               │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  FEATURE EXTRACTION (Pathway B — Production)                           │
│  File: obliex_model_comparison_cpu.py  [lines 217–299]                 │
│  Featurizers:                                                           │
│    - matminer Stoichiometry() → ~4 features                            │
│    - matminer ElementProperty (magpie) → ~30 features                  │
│    - matminer DensityFeatures() → ~3 features                          │
│    - pymatgen lattice → 3 features                                      │
│    - M3GNet GNN embedding → 64 features (if DGL available)             │
│  Output: ~50–60 real feature columns per material                       │
│                                                                         │
│  FEATURE EXTRACTION (Pathway A — Composition Only)                      │
│  File: 03_feature_engineering/Feature_Extraction_343.py                │
│  Class: SSEFeatureExtractor.extract_from_composition()                  │
│  Output: 343 features from formula + ElementalDatabase                  │
│  Doc: FEATURE_DICTIONARY.md                                            │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  FEATURE ALIGNMENT / REDUCTION                                          │
│  File: obliex_model_comparison_cpu.py  [lines 331–347]                 │
│  Operation: X_all.reindex(columns=expected_343, fill_value=0)          │
│  Purpose: Align ~53 real features to model's 343-column expectation    │
│           Missing columns filled with 0                                 │
│  Output 1: X_343 (343 columns, for Model 1)                            │
│  Output 2: X_312 (312 columns, for Model 2)                            │
│  Cached: 04_feature_reduction/final_features/                          │
│  Doc: FEATURE_DIMENSION_TRACE.md                                       │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  MODEL 1 — ACTIVATION ENERGY PREDICTION                                │
│  File: obliex_model_comparison_cpu.py  [lines 330–343]                 │
│  Function: predict_ea_and_A()                                           │
│  Sub-steps:                                                             │
│    1. X_343 → QuantileTransformer → X_qt  [line 333]                  │
│    2. X_343 → 7 base models → base_preds  [lines 336–338]             │
│    3. X_qt  → MLP sub-models → mlp_preds  [lines 339–340]             │
│    4. [base_preds | mlp_preds] → Ridge meta → log_pred  [line 342]    │
│    5. Ea = clip(expm1(log_pred)/10, 0.005, 5.0)  [line 343]           │
│  Output: barrier_pred [eV] array                                        │
│  Model files: v5_base_models.pkl, v5_mlp_models.pkl,                  │
│               v5_quantile_transformer.pkl, v5_meta_model.pkl           │
│  Doc: MODEL_DICTIONARY.md                                              │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  MODEL 2 — PRE-EXPONENTIAL FACTOR PREDICTION                           │
│  File: obliex_model_comparison_cpu.py  [lines 345–347]                 │
│  Function: predict_ea_and_A()                                           │
│  Operation: X_312 → LightGBM → log10_A_pred                           │
│  Output: log10_A_pred [log10(S·K/cm)] array                            │
│  Model file: v5_model2_A.pkl                                           │
│  Doc: MODEL_DICTIONARY.md                                              │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PHYSICS — ARRHENIUS TEMPERATURE SWEEP                                 │
│  File: obliex_model_comparison_cpu.py  [lines 354–411]                 │
│  Function: temperature_sweep()                                          │
│  Inputs: Ea [eV], log10(A), T ∈ {300, 325, ..., 750} K (19 points)   │
│  Formula: log10(σ) = log10(A) - log10(T) - Ea/(ln10·kB·T)            │
│  Output: σ(T) at each temperature; best-match T*; best σ              │
│  kB: 8.617333262145e-5 eV/K (hardcoded, line 136)                     │
│  Doc: FORMULA_REFERENCE.md, 06_physics/arrhenius/                     │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  RANKING — CANDIDATE PRIORITIZATION                                    │
│  Documentation: RESULT_DICTIONARY.md, 07_ranking/candidate_ranking/   │
│  Metrics: HES, DRF, TEF, TFI                                           │
│  ⚠️  Python implementation NOT VERIFIED FROM AVAILABLE PROJECT FILES   │
│  DRF is calculable: DRF = exp(-Ea / (kB × 300))                       │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  OUTPUT                                                                 │
│  Files:                                                                 │
│    - 08_predictions/final_results/obliex_v6_final_predictions.csv     │
│    - 10_benchmarks/cpu/ (generated: obliex_results_cpu.csv)           │
│    - SHOW_ME_HOW_REPORT.md (per-material audit report)                 │
│    - MASTER_TRACEABILITY.csv (full sample provenance)                  │
│  Formats: CSV, Markdown, PNG plots                                      │
│  UI: 09_visualizations/stitch_ui/ (Flask API + 4-page web dashboard)  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## File-Function Cross-Reference

| Stage | File | Key Function | Input | Output |
|-------|------|-------------|-------|--------|
| Data loading | `obliex_model_comparison_cpu.py` | `load_data()` L149 | CSV paths | DataFrames |
| Feature extraction | `obliex_model_comparison_cpu.py` | `extract_features_for_id()` L231 | mat_id + CIF dir | Feature dict |
| Feature matrix build | `obliex_model_comparison_cpu.py` | `extract_all_features()` L274 | mat_id list | DataFrame X |
| Model loading | `obliex_model_comparison_cpu.py` | `load_models()` L304 | pkl paths | 5 model objects |
| Prediction | `obliex_model_comparison_cpu.py` | `predict_ea_and_A()` L330 | X_all | Ea, log10_A |
| Physics sweep | `obliex_model_comparison_cpu.py` | `temperature_sweep()` L356 | Ea, A, targets | Results DataFrame |
| Visualization | `obliex_model_comparison_cpu.py` | `make_plots()` L457 | Results DataFrame | PNG file |
| Composition features | `Feature_Extraction_343.py` | `SSEFeatureExtractor.extract_from_composition()` L258 | Formula string | 343-dim dict |
| Audit report | `tools/explain_sample.py` | `explain_sample()` | Sample ID/formula | SHOW_ME_HOW_REPORT.md |

---

## Data Flow Diagram (Simplified)

```
01_raw_data/cif/*.cif
        │
        │ pymatgen + matminer
        ▼
Feature Matrix (X_all) [N × ~53]
        │
        │ column alignment (fill_value=0)
        ▼
X_343 [N × 343] ──────────────────────────────┐
        │                                      │
        │ QT → MLP + Base models               │
        ▼                                      ▼
Ridge meta-regressor                  X_312 [N × 312]
        │                                      │
        ▼                                      │ LightGBM
  barrier_pred [eV]                            ▼
        │                             log10_A_pred
        │                                      │
        └──────────────┬───────────────────────┘
                       │ Arrhenius σ(T)
                       ▼
            σ(300K), σ(600K), σ(T*)
                       │
                       ▼
            08_predictions/final_results/
```

---

## Test Coverage Map

| Pipeline Stage | Test File | Test Type |
|---------------|-----------|-----------|
| Feature names | `12_tests/unit/test_feature_names.py` | Unit |
| Feature extraction | `12_tests/unit/test_feature_extractor.py` | Unit |
| Arrhenius physics | `12_tests/unit/test_arrhenius_physics.py` | Unit |
| Full pipeline | `12_tests/integration/test_pipeline_end_to_end.py` | Integration |
| Reference results | `12_tests/reference_results/reference_arrhenius.json` | Regression |
