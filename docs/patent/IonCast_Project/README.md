# ⚡ IonCast: Solid-State Electrolyte Ionic Conductivity & Transport Property Surrogate Engine

## 📌 Executive Summary

**IonCast** is an end-to-end, physically grounded machine learning surrogate platform for solid-state electrolyte (SSE) material discovery and property prediction. Built specifically for Li-ion and solid-state battery informatics, IonCast maps crystal structure input (CIF format) and elemental composition into fundamental ionic transport metrics:

1. **Activation Energy ($E_a$)** [eV] — Energy barrier for alkali ion hopping.
2. **Pre-Exponential Factor ($\sigma_0$ / $A$)** [S·K/cm] — Attempt frequency and ion mobility channel factor.
3. **Ionic Conductivity ($\sigma(T)$)** [S/cm or mS/cm] — Temperature-dependent Arrhenius transport across $T \in [300\text{K}, 750\text{K}]$.
4. **Transport & Candidate Ranking Metrics**:
   - High Energy Stability (HES)
   - Diffusion Rate Factor (DRF)
   - Transport Efficiency Factor (TEF)
   - Transport Figure of Merit (TFI)

---

## 🏛️ System Architecture & Data Flow

```text
INPUT (CIF / Composition)
  │
  ▼
PARSING (pymatgen / ASE / Structure Engine)
  │  ├── 02_data_processing/parsing/CIF_PARSING.md
  │  └── CIF validation & coordinate extraction
  ▼
VALIDATION & PREPROCESSING
  │  ├── Invalid structure filtering & fallback mechanisms
  │  └── NaN / Infinity safety checks
  ▼
FEATURE EXTRACTION (343 Features Vector)
  │  ├── Elemental (40) ── Atomic mass, radius, electronegativity, valence
  │  ├── Structural (40) ── Lattice vectors, volume, density, space group
  │  ├── Electronic/Mechanical (70) ── Band gap, formation energy, K, G, E, Poisson
  │  └── Non-linear & Interaction (193) ── Ratios, logs, products, Debye proxies
  ▼
FEATURE REDUCTION & NORMALIZATION
  │  └── QuantileTransformer / StandardScaler (Fit on train set only — 0 leakage)
  ▼
DUAL-MODEL INFERENCE LAYER
  │  ├── Model 1: Stacked Ensemble (7 base models + Meta-Regressor) ──▶ Predicts Ea [eV]
  │  ├── Model 2: LightGBM Regressor ──▶ Predicts Pre-exponential factor A [S·K/cm]
  │  └── Model 6: Residual Error Corrector ──▶ Corrects domain shift for experimental data
  ▼
PHYSICAL LAWS LAYER (Arrhenius Transport)
  │  └── σ(T) = (A / T) * exp(-Ea / (k_B * T))
  ▼
CANDIDATE RANKING ENGINE
  │  └── Multi-objective score computation: HES, DRF, TEF, TFI
  ▼
OUTPUT & VISUALIZATION
  │  ├── JSON API Response (Flask server /predict)
  │  ├── Material Design 3 UI Dashboard (Stitch UI 4-page suite)
  │  └── CSV / Parquet Reports & Traceability Audits
```

---

## 📁 Repository Directory Structure

```text
IonCast_Project/
├── README.md                           # Master Overview & Architecture (This File)
├── PROJECT_MANIFEST.md                 # Complete File Catalog & Lineage
├── CHANGELOG.md                        # Version History (v1 -> v5 -> v6)
├── REPRODUCIBILITY.md                  # 1-to-1 Step-by-Step Reproduction Guide
├── DATA_DICTIONARY.md                  # Complete Column Data Schema
├── FEATURE_DICTIONARY.md               # Provenance for all 343 Features
├── MODEL_DICTIONARY.md                 # Ensemble Architecture & Weights Catalog
├── FORMULA_REFERENCE.md                # Latex Scientific Formulas & Code Line Mappings
├── PATENT_TRACEABILITY.md              # Mapping Patent Claims to Code Functions
├── MATTERGEN_COMPARISON.md             # Benchmark vs MatterGen Generative Baseline
├── FEATURE_DIMENSION_TRACE.md          # 343 Feature Origin & Vector Splitting
├── RESULT_DICTIONARY.md                # Final Output Metrics & Meanings
├── SHOW_ME_HOW_REPORT.md               # Audit Template for Any Material ID
├── ERROR_REPORT.md                     # Failure Modes & Edge Case Auditing
├── MASTER_TRACEABILITY.csv             # Full Sample-to-Result Provenance Table
├── CUSTOMER_QUESTIONS.md               # Direct Q&A Mapping for Auditors
├── PROJECT_MAP.md                      # Flow Diagram from CIF to Ranking
│
├── 01_raw_data/                        # Raw CIFs, datasets, and source metadata
├── 02_data_processing/                 # Loaders, parsers, and structure validators
├── 03_feature_engineering/             # 343 Feature extraction engine & elemental DB
├── 04_feature_reduction/               # Cached feature vectors & transformation matrices
├── 05_models/                          # Trained models for Ea, A, and residual correctors
├── 06_physics/                         # Arrhenius conductivity equations & thermal sweeps
├── 07_ranking/                         # HES, DRF, TEF, TFI candidate ranking algorithms
├── 08_predictions/                     # Predictions output files & reference results
├── 09_visualizations/                  # Web dashboard (Stitch UI) & plot generators
├── 10_benchmarks/                      # Benchmark scripts for CPU execution
├── 11_models_and_artifacts/            # Serialized model pickles & scalers
├── 12_tests/                           # Test suite (unit, integration, regression)
├── 13_logs/                            # Execution and error logs
├── 14_patent/                          # Patent specification & code mapping
├── 15_mattergen/                       # MatterGen comparative analysis
├── 16_environment/                     # Environment requirement specifications
├── 17_documentation/                   # User, developer, and customer guides
└── tools/                              # Audit CLI scripts & feature dictionary generator
```

---

## 🚀 Quick Start Guide

### 1. Environment Setup
```powershell
# Navigate to project directory
cd IonCast_Project

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install exact verified dependencies
pip install -r 16_environment/requirements.txt
```

### 2. Run Automated Test Suite
```powershell
python -m unittest discover -s 12_tests/unit -p "test_*.py"
python -m unittest discover -s 12_tests/integration -p "test_*.py"
```

### 3. Generate 360° Material Traceability Audit (Show Me How)
```powershell
# Perform full provenance audit for a sample material
python tools/explain_sample.py --sample mp-1001069
```

### 4. Launch Interactive UI & Flask API
```powershell
python 09_visualizations/stitch_ui/start_ui.py
```
This launches the Flask backend server on `http://localhost:5000` and automatically opens the 4-page Material Design 3 Stitch UI in your default browser.

---

## 🔍 Key Traceability Questions & Quick File References

| Question | File / Tool |
| :--- | :--- |
| **Where did this feature come from?** | [FEATURE_DICTIONARY.md](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/IonCast_Project/FEATURE_DICTIONARY.md) |
| **Which CIF produced this feature?** | [02_data_processing/parsing/CIF_PARSING.md](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/IonCast_Project/02_data_processing/parsing/CIF_PARSING.md) |
| **How was Arrhenius conductivity calculated?** | [FORMULA_REFERENCE.md](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/IonCast_Project/FORMULA_REFERENCE.md) |
| **Which model predicted Activation Energy ($E_a$)?** | [MODEL_DICTIONARY.md](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/IonCast_Project/MODEL_DICTIONARY.md) |
| **Which patent claim does this code map to?** | [PATENT_TRACEABILITY.md](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/IonCast_Project/PATENT_TRACEABILITY.md) |
| **How does IonCast compare to MatterGen?** | [MATTERGEN_COMPARISON.md](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/IonCast_Project/MATTERGEN_COMPARISON.md) |
| **How do I reproduce all results from scratch?** | [REPRODUCIBILITY.md](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/IonCast_Project/REPRODUCIBILITY.md) |
| **Audit sample X step-by-step** | `python tools/explain_sample.py --sample <sample_id>` |

---

## 🔬 Scientific Methodology & Integrity Guarantee

IonCast rigorously maintains data leakage prevention:
- **Normalization Isolation**: `QuantileTransformer` and `StandardScaler` are fitted **strictly on the 9,956 computational training split**, and applied (without re-fitting) to held-out evaluation sets (321 experimental Obliex samples).
- **Physical Law Scaffolding**: Machine learning models predict scalar thermodynamic parameters ($E_a, \sigma_0$), while temperature dependence ($\sigma(T)$) is evaluated deterministically via statistical thermodynamics (Arrhenius equation), preventing unphysical temperature non-monotonicities.
