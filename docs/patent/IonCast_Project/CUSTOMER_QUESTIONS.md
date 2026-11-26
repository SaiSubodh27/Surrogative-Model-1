# ❓ IonCast Customer Questions — Direct Q&A Reference Guide

This document provides direct, specific answers to the most common technical audit questions. Every answer points to the exact file, line, or function that supports it.

---

## Q1: Where did this feature come from?

**Answer framework**:

```
Feature Name
    ↓
FEATURE_DICTIONARY.md → Family + Feature ID
    ↓
Code File: 03_feature_engineering/Feature_Extraction_343.py
    ↓
Class: SSEFeatureExtractor
    ↓
Method: extract_from_composition(formula, properties_dict)
    ↓
Specific line for that feature (see FEATURE_DICTIONARY.md column "Code Line")
```

**Example** — Where did `electronegativity_mean` come from?
- **File**: `03_feature_engineering/Feature_Extraction_343.py`
- **Line**: 313
- **Formula**: `np.mean(ens) / np.mean(list(counts.values()))` where `ens = [EN_i * count_i for each element]`
- **Source data**: `ElementalDatabase` Pauling electronegativity values (lines 35–66)

---

## Q2: Which CIF produced this feature?

**Answer**: Features from the production pipeline are derived from CIFs in the format `{material_id}.cif`.

**CIF-to-feature traceability**:
1. `mat_id` (e.g., `mp-1001069`) → CIF path: `01_raw_data/cif/mp-1001069.cif`
2. CIF loaded at `obliex_model_comparison_cpu.py` line 240: `Structure.from_file(str(cif_path))`
3. Material ID → feature row index in feature matrix `X_all` (keyed by `material_id`)
4. Full CIF index available at: `01_raw_data/metadata/cif_index.csv`

**Automated lookup**:
```powershell
python IonCast_Project/tools/explain_sample.py --sample mp-1001069
```

---

## Q3: How was the CIF parsed?

**Answer**:
- **Library**: `pymatgen 2024.x` (see `16_environment/requirements.txt`)
- **Function**: `pymatgen.core.Structure.from_file(cif_path)`
- **Code file**: `10_benchmarks/cpu/obliex_model_comparison_cpu.py`
- **Code line**: 240
- **Full protocol**: `02_data_processing/parsing/CIF_PARSING.md`

**What is extracted**:
| Property | pymatgen API | Code Line |
|----------|-------------|-----------|
| Composition | `structure.composition` | 241 |
| Formula | `comp.reduced_formula` | 242 |
| Density | `DensityFeatures().featurize(structure)` | 257 |
| Lattice a | `structure.lattice.a` | 262 |
| Unit cell volume | `structure.lattice.volume` | 263 |
| Volume per atom | `lattice.volume / structure.num_sites` | 264 |

---

## Q4: Which library was used for feature extraction?

**Two different libraries depending on the pathway**:

| Pathway | Library | Version | Usage |
|---------|---------|---------|-------|
| Production (Pathway B) | `pymatgen` | See requirements.txt | CIF structure parsing |
| Production (Pathway B) | `matminer` | See requirements.txt | MAGPIE ElementProperty, Stoichiometry, DensityFeatures |
| Composition-only (Pathway A) | Custom `ElementalDatabase` | Built-in (no external lib) | `Feature_Extraction_343.py` SSEFeatureExtractor |

---

## Q5: What calculation produced the feature?

**Answer**: Refer to `FEATURE_DICTIONARY.md` column "Calculation" for each feature.

**Example** — How was `polarity_index` calculated?
- **Formula**: `EN_max - EN_min` (electronegativity range)
- **Code**: `Feature_Extraction_343.py` line 338: `features['polarity_index'] = features['electronegativity_max'] - features['electronegativity_min']`
- **Note**: This is identical to `electronegativity_range` (F017) by coincidence of implementation

---

## Q6: Where is that calculation in the code?

| Calculation | File | Line(s) |
|------------|------|---------|
| Arrhenius σ(T) | `obliex_model_comparison_cpu.py` | 142–144 |
| log10(σ) form | `obliex_model_comparison_cpu.py` | 138–140, 376–378 |
| Ea decode | `obliex_model_comparison_cpu.py` | 342–343 |
| CIF parsing | `obliex_model_comparison_cpu.py` | 240–265 |
| Feature extraction | `Feature_Extraction_343.py` | 258–389 |
| Model 1 inference | `obliex_model_comparison_cpu.py` | 330–343 |
| Model 2 inference | `obliex_model_comparison_cpu.py` | 345–347 |
| Temperature sweep | `obliex_model_comparison_cpu.py` | 354–411 |
| Best-T selection | `obliex_model_comparison_cpu.py` | 383–388 |

---

## Q7: What unit does this feature have?

**Refer to**: `FEATURE_DICTIONARY.md` column "Units" for all 343 features.

**Quick reference for common features**:
| Feature | Unit |
|---------|------|
| `atomic_mass_mean` | g/mol |
| `atomic_radius_mean` | Å |
| `electronegativity_mean` | Pauling scale (dimensionless) |
| `ionization_potential_mean` | eV |
| `electron_affinity_mean` | eV |
| `band_gap_estimate` | eV |
| `bulk_modulus_estimate` | GPa |
| `debye_temperature` | K |
| `formation_energy_estimate` | eV/atom |

---

## Q8: Was the feature transformed?

**Answer**: Depends on which model uses it.

| Model | Transformer | Applied to |
|-------|------------|------------|
| Model 1 — MLP sub-models | `QuantileTransformer` (uniform normalization) | All 343 features |
| Model 1 — Base tree models | StandardScaler (z-score normalization) | All 343 features |
| Model 2 — LightGBM | No explicit transformation (tree-based, robust to scale) | 312 features |

**Important**: Transformers are **fitted on the training set** and applied (without re-fitting) to new data.

---

## Q9: Which model consumed it?

| Feature Range | Model |
|--------------|-------|
| All 343 features (aligned to `qt.feature_names_in_`) | Model 1 (Ea prediction) — both base and MLP sub-models |
| 312 features (aligned to `model_A.feature_name_`) | Model 2 (log10(A) prediction) — LightGBM |

---

## Q10: How was conductivity calculated?

**Formula**: $\sigma(T) = \frac{A}{T} \cdot \exp\!\left(\frac{-E_a}{k_B T}\right)$

**Step by step**:
1. Model 1 predicts **Ea** [eV]
2. Model 2 predicts **log10(A)** → **A = 10^log10_A** [S·K/cm]
3. For each T in {300, 325, ..., 750} K:
   - `log10_sig = log10(A) - log10(T) - Ea / (ln10 × kB × T)`
   - `σ(T) = 10^log10_sig`
4. Best T* is selected where `|log10(σ_pred) - log10(σ_true)|` is minimized

**Code**: `obliex_model_comparison_cpu.py` lines 375–388  
**Reference**: `FORMULA_REFERENCE.md` Sections 1a, 1b

---

## Q11: How was ranking calculated?

**Answer**: See `RESULT_DICTIONARY.md` Sections 4 and `FORMULA_REFERENCE.md` Section 5.

> [!WARNING]
> The HES, DRF, TEF, TFI **Python implementation code was NOT found** in available project files. The formulas exist in documentation but the executable ranking code requires further investigation. See `PATENT_TRACEABILITY.md` Claim Group D.

---

## Q12: Which patent claim does this correspond to?

**Refer to**: `PATENT_TRACEABILITY.md`

| Technical Feature | Claim | Status |
|------------------|-------|--------|
| Surrogate ML for ionic conductivity | A1 | ✅ IMPLEMENTED |
| Dual-model Ea + A decomposition | A2 | ✅ IMPLEMENTED |
| Stacked ensemble architecture | A3 | ✅ IMPLEMENTED |
| Compositional feature extraction | B1 | ✅ IMPLEMENTED |
| 343-dimensional feature vector | B2 | ✅ IMPLEMENTED |
| CIF parsing via pymatgen | B3 | ✅ IMPLEMENTED |
| M3GNet GNN embedding | B4 | ⚠️ PARTIALLY VERIFIED |
| Arrhenius temperature dependence | C1 | ✅ IMPLEMENTED |
| Multi-objective ranking (HES/DRF/TEF/TFI) | D1 | ❌ NOT VERIFIED |

---

## Q13: Can you reproduce this result?

**Yes** — all inference steps are deterministic. Follow `REPRODUCIBILITY.md` for exact commands.

**Key conditions for reproducibility**:
1. Same Python version (3.10 or 3.11)
2. Same package versions (see `16_environment/requirements.txt`)
3. Same model files (6 `.pkl` files in `11_models_and_artifacts/trained_models/`)
4. Same input CIF / formula

---

## Q14: What happens if the CIF is invalid?

**Answer**: See `ERROR_REPORT.md` Category 1.

- `pymatgen` raises a parse exception
- This is caught by `except Exception: n_bad += 1` in `extract_all_features()`
- The material is excluded from the feature matrix silently
- `n_bad` counter is incremented and printed at end of extraction

---

## Q15: What happens if a feature is missing?

**Answer**: Depends on cause:

| Cause | Behavior |
|-------|----------|
| Element not in ElementalDatabase (30 elements) | Returns `0` silently |
| Featurizer exception (matminer) | Silent `except: pass` → feature group omitted |
| Feature name not in model's expected columns | `fill_value=0` via `reindex()` |
| NaN in feature matrix | `fillna(median)` applied at line 297 |

**Reference**: `ERROR_REPORT.md` Categories 1 and 6

---

## Q16: Which version generated this result?

| Component | Version | Source |
|-----------|---------|--------|
| Training data | v5 (lithium_dataset_full_cleaned.csv) | `01_raw_data/csv/` |
| Base/MLP models | v5 (`v5_*.pkl`) | `11_models_and_artifacts/trained_models/` |
| Domain corrector | v6 (`v6_corrector_model.pkl`) | `11_models_and_artifacts/trained_models/` |
| Feature engine | SSEFeatureExtractor (composition) / matminer MAGPIE (production) | — |
| Physics law | Arrhenius v1.0 (unchanged since v4) | — |

**Note**: The project does not use git tags or semantic versioning. Versions are identified by file prefixes (`v5_`, `v6_`) only.
