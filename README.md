# System and Method for Screening Crystalline Solid-Electrolyte Materials by Physics-Constrained Dual-Parameter Prediction of Ionic Conductivity from Crystallographic Structure Data

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Materials Project](https://img.shields.io/badge/Materials%20Project-API%20Enabled-green.svg)](https://materialsproject.org/)
[![Pymatgen](https://img.shields.io/badge/Pymatgen-Crystallography-orange.svg)](https://pymatgen.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Patent Published](https://img.shields.io/badge/Patent%20Status-Published%20u%2Fs%2011A-red.svg)](#patent-traceability)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-IonCast--Solid--State--Batteries-yellow)](https://huggingface.co/SaiSubodh/IonCast-Solid-State-Batteries)

**Team Name:** Solid State Batteries  
**Technical Field:** Computational Materials Science, Materials Informatics, Electrochemical Engineering  
**Patent Metadata:** Computer Science; filed 09/07/2026, published 10/07/2026 under Section 11A  
**Independent Claims:** Claim 1 (System), Claim 11 (Method), Claim 14 (Trained Predictor Generation)  
**Patent Drawings Reference:** FIG. 1A to FIG. 8 (Sheets 1 to 8)  

---

## 📖 Executive Summary & Invention Overview

Solid electrolytes for electrochemical cells, including lithium-ion and sodium-ion batteries, must exhibit sufficiently high ionic conductivity ($\sigma > 10^{-3}\text{ S/cm}$) together with thermodynamic and mechanical stability. Conventional approaches rely on first-principles Density Functional Theory (DFT) Nudged Elastic Band (NEB) calculations (taking weeks per crystal) or empirical trial-and-error that either predict conductivity directly as an unconstrained single target or discard crystallographic site occupancies, vacancies, and disorder.

This invention provides **IonCast**: an end-to-end computer-implemented screening system operating directly on machine-readable Crystallographic Information Files (CIF) without requiring DFT or MD simulations during deployment inference. IonCast decomposes transport prediction into a **physics-constrained dual-parameter framework**:
1. **First Transport Parameter:** Activation energy barrier ($E_a$ in $\text{eV}$) representing migration kinetics (Predictive Head 104, 403).
2. **Second Transport Parameter:** Pre-exponential factor ($\log_{10} A$ in $\text{S}\cdot\text{K/cm}$) representing vibrational attempt frequency and entropy (Predictive Head 107, 404).
3. **Physics-Constrained Conductivity Engine (Ref 106, 407):** Recombines the parameters deterministically via the Arrhenius relation:
   $$\sigma(T) = \frac{A}{T} \exp\left(-\frac{E_a}{k_B T}\right) \iff \log_{10}(\sigma T) = \log_{10}(A) - \frac{E_a}{\ln(10) k_B T}$$

---

## 🏛️ System Architecture (FIG. 1A to FIG. 8 Traceability)

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                IONCAST PATENT PIPELINE (FIG. 1A)                            │
├──────────────┬──────────────────┬─────────────────┬─────────────────────────────────────────┤
│ Stage        │ Ref Numeral      │ Primary Engine  │ Functionality                           │
├──────────────┼──────────────────┼─────────────────┼─────────────────────────────────────────┤
│ Stage 1      │ 100 ➔ 101        │ Parsing & Norm. │ Validates CIF, preserves occupancy/voids│
│ Stage 2      │ 102 (110–113)    │ Multi-Modal Ext.│ 343 features (Matminer, Pymatgen, GNN)  │
│ Stage 3      │ 103 (120–123)    │ FCAA Refinement │ 4-stage reduction (343 ➔ 60–80 feats)   │
│ Stage 4A     │ 104 (211–220)    │ IonCast-Ea Head │ 6-model stacked ensemble + RidgeCV meta │
│ Stage 4B     │ 107 (321–326)    │ IonCast-A Head  │ 5-fold stratified LightGBM ensemble     │
│ Stage 5      │ 106 (407)        │ Arrhenius Engine│ Monotonic thermal conductivity layer    │
│ Stage 6      │ 108 (600–615)    │ HES/DRF Screener│ 4-condition gate & uncertainty scoring  │
└──────────────┴──────────────────┴─────────────────┴─────────────────────────────────────────┘
```

---

## ⚖️ Model Suite Hierarchy: Core Patent Models & Upgraded Extensions

| Model Tier | Patent Status | Input Format | Target Output | Primary Algorithm | Validation Performance |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Model 2 (V5)**<br/>Base Surrogate | **CORE PATENT MODEL**<br/>(Claims 1, 11, 14; FIG. 1–5) | CIF + Materials Project data<br/>(Lattice & Elasticity) | Dual: DFT $E_a\text{ (eV)}$ +<br/>Prefactor $\log_{10} A$ | FCAA + Stacking Meta-Ensemble<br/>(6 base learners + RidgeCV) | **$R^2 = +0.8229$**<br/>$\text{MAE} = 0.1872\text{ eV}$<br/>*(Near chemical accuracy)* |
| **Model 3 (V6)**<br/>OBLiEx Corrector | **CORE PATENT MODEL**<br/>(Claims 1, 8, 11; FIG. 1B, 8) | CIF + Baseline Prediction<br/>(145 Descriptors) | Exp. Reality Gap:<br/>$\Delta = \log_{10}\sigma_{\text{exp}} - \log_{10}\sigma_{\text{base}}$ | LightGBM Gradient Boosting<br/>(5-fold stratified CV) | **$R^2 = +0.9387$**<br/>$\text{MAE} = 0.4843\text{ log}$<br/>*(93.9% variance explained)* |
| **Model 1 (V4)**<br/>CIF-Free PIML | **UPGRADED VERSION 1**<br/>(Next-Gen Extension; 19 Feats) | Chemical formula only<br/>(Zero CIF required; e.g. `Li10GeP2S12`) | Experimental $\log_{10}\sigma$<br/>at $300\text{ K}$ directly | ExtraTrees Regressor<br/>(300 trees, max depth 16) | **$R^2 = +0.5382$**<br/>$\text{MAE} = 0.9033\text{ log}$<br/>*(72.5% within 1 order)* |
| **Model 4 (V8)**<br/>Pure ML Geometric | **UPGRADED VERSION 2**<br/>(Next-Gen Extension; 190 Feats) | 3D CIF Coordinates $(x,y,z)$<br/>(Voronoi & Wyckoff) | DFT Min Hopping Barrier<br/>$E_a\text{ (eV)}$ | Voronoi + ExtraTrees<br/>(100 trees on 9,877 NEB paths) | **$R^2 = +0.7902$**<br/>$\text{MAE} = 0.1210\text{ eV}$<br/>*(Microscopic bottleneck capture)* |

---

## 🔬 Core Patent Methodologies

### 1. Feature-Correlation Accommodation Algorithm (FCAA - FIG. 5)
Addresses multicollinearity across multi-modal crystallographic spaces:
* **Step 1 (Ref 120):** Variance filtering removes near-constant features with $\text{std} < 0.01$ ($343 \rightarrow 278\text{--}283$).
* **Step 2 (Ref 121):** Pairwise correlation removal drops one feature from each pair where $|\text{Pearson } r| > 0.92$ ($278\text{--}283 \rightarrow 115\text{--}125$).
* **Step 3 (Ref 122):** Gain-based importance ranking trains preliminary LightGBM, retaining features accounting for $>99.5\%$ cumulative gain ($115\text{--}125 \rightarrow 60\text{--}80$).
* **Step 4 (Ref 123):** Final accommodation pass eliminates any residual pair collinearity ($60\text{--}80$ compact descriptors).

### 2. Holistic Electrolyte Score (HES) & Doping Response Gate (FIG. 6)
Computes a non-compensatory composite score:
$$\text{HES} = (K \times T) \times (S \times R)$$
where $K$ is Kinetics ($E_a$), $T$ is Transport (pathway width & percolation), $S$ is Stability ($E_{\text{hull}}$), and $R$ is Robustness (pathway adaptability). If any single component is zero, $\text{HES} = 0$.

For aliovalent dopant evaluation, the **Doping Response Function (DRF)**:
$$\text{DRF} = \frac{\text{HES}_{\text{doped}} - \text{HES}_{\text{base}}}{\text{HES}_{\text{base}}}$$
requires all four acceptance criteria to be satisfied simultaneously:
$$\text{Cond (a): } \text{DRF} > 0 \quad \land \quad \text{Cond (b): } S \text{ preserved} \quad \land \quad \text{Cond (c): } P_{\text{perc}} \ge \text{base} \quad \land \quad \text{Cond (d): } R_{\text{inst}} \le \text{threshold}$$

---

## 🛠️ Tools and Technologies Learned and Used

* **Programming Languages:** Python 3.11 / 3.13, PowerShell, Bash, C/C++ (Pymatgen Voronoi Cython backends).
* **Materials Informatics & Crystallography:** Pymatgen (`Structure`, `CrystalNN`, `SpacegroupAnalyzer`, `StructureGraph`), Materials Project REST API, Shannon crystal ionic radius tables, Magpie elemental representations.
* **Machine Learning & Scientific Computing:** Scikit-Learn (`ExtraTreesRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, `Pipeline`, `RidgeCV`, `KFold`), LightGBM (`LGBMRegressor`), NumPy, SciPy, Pandas, Joblib.
* **Optimization & Validation Methodologies:** 4-stage FCAA dimensionality reduction, Out-Of-Fold (OOF) 5-fold and 10-fold cross-validation, Residual Delta modeling ($\Delta = \text{True} - \text{Base}$).
* **Documentation & Reproducibility:** Jupyter Notebooks (`nbconvert`), Git & GitHub, Hugging Face Hub, ReportLab & Python-Docx, KaTeX/LaTeX equations.

---

## 🚀 Quick Start Guide

### 1. Installation & Environment Setup

```bash
git clone https://github.com/SaiSubodh27/Surrogative-Model-1.git
cd "Surroggative modesl"

python -m venv .venv
source .venv/bin/activate       # On Linux/macOS
# or: .venv\Scripts\activate    # On Windows PowerShell

pip install -r requirements.txt
```

### 2. Run Single-Material Inference

#### A. Predict from Chemical Formula (CIF-Free Model 1 - V4):
```bash
python models/01_model_v4_physics_hybrid/predict.py --formula Li10GeP2S12
```

#### B. Predict from Crystal CIF File (Models V5, V6, V8):
```bash
python predict_universal_ionic_conductivity.py --cif data/cif/1541472.cif
```

### 3. Reproduce All Training from Scratch

```bash
jupyter nbconvert --to notebook --execute IonCast_Master_Full_Retrain_All_Models.ipynb --output executed_retrain.ipynb
```

---

## 📁 Repository Directory Structure

```
├── IonCast_Master_Full_Retrain_All_Models.ipynb    # Executable master notebook (All 4 models)
├── Solid_State_Batteries_Project_Review_Document.pdf # Formal Review Document (PDF)
├── Solid_State_Batteries_Project_Review_Document.docx# Formal Review Document (DOCX)
├── Solid_State_Batteries_Project_Review_Document.md  # Formal Review Document (Markdown)
├── FEATURE_ENGINEERING_MASTER_DEFENSE_GUIDE.md     # In-depth feature derivations & defense guide
├── DATASETS_FEATURES_AND_RESULTS.md                # Comprehensive data audit & schema
├── requirements.txt                                # Project dependencies
│
├── models/
│   ├── 01_model_v4_physics_hybrid/                 # Tier 1: CIF-Free PIML Model
│   │   ├── artifacts/ (cif_free_piml_ea_model.pkl, cif_free_piml_features.json)
│   │   ├── train.py & predict.py
│   ├── 02_model_v5_base_surrogate/                 # Tier 2: Base Surrogate (CORE PATENT MODEL)
│   │   ├── artifacts/ (v5_meta_model.pkl, v5_fcaa_features.json, v5_model2_A.pkl)
│   │   ├── train.py & predict.py
│   ├── 03_model_v6_obliex_corrector/               # Tier 3: OBLiEx Domain Adaptation (CORE PATENT MODEL)
│   │   ├── artifacts/ (v6_corrector_model.pkl, v6_features.json)
│   │   ├── train.py & predict.py
│   └── 04_model_v8_pure_ml/                        # Tier 4: Pure ML Geometric Pipeline
│       ├── artifacts/ (v8_ea_model.pkl, v8_features.json)
│       ├── train.py & predict.py
│
├── datasets/                                       # Clean, audited benchmark datasets
│   ├── v8_training_dataset.csv                     # 9,877 DFT-NEB simulation barriers
│   ├── obliex_with_features.csv                    # 292 experimental impedance samples
│   ├── v5_merged_training_dataset.csv              # 1,027 curated MP crystal relaxations
│   └── zip_eval/materialformula_LiNa_afterSD.csv   # 971 scraped experimental papers
│
└── src/                                            # Core feature engineering engines
    └── features/
        ├── Feature_Extraction_343.py               # 343-feature thermodynamic extractor
        └── feature_extractor.py                    # V5/V6 feature alignment
```

---

## 👥 Authors & Institutional Submission

* **Team Name:** Solid State Batteries
* **GitHub Repository:** [https://github.com/SaiSubodh27/Surrogative-Model-1](https://github.com/SaiSubodh27/Surrogative-Model-1)
* **Hugging Face Model Repository:** [https://huggingface.co/SaiSubodh/IonCast-Solid-State-Batteries](https://huggingface.co/SaiSubodh/IonCast-Solid-State-Batteries)
* **Google Drive Submission:** [Shared Review Folder](https://drive.google.com/drive/folders/14gKg7GIL3hMllnTtsIy8MNBe9AjpYJym?usp=sharing)
