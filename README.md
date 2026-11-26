# System and Method for Screening Crystalline Materials Using Dual Parameter Ionic Conductivity Prediction

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Materials Project](https://img.shields.io/badge/Materials%20Project-API%20Enabled-green.svg)](https://materialsproject.org/)
[![Pymatgen](https://img.shields.io/badge/Pymatgen-Crystallography-orange.svg)](https://pymatgen.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Patent Published](https://img.shields.io/badge/Patent%20Status-Published%20u%2Fs%2011A-red.svg)](#patent-traceability)

**Team Name:** Solid State Batteries  
**Field of Invention:** Computer Science / Computational Materials Informatics  
**Patent Metadata:** Filed 09/07/2026, Published 10/07/2026 under Section 11A  

---

## 📖 Executive Summary

Solid-state lithium and sodium batteries represent the next technological leap in energy storage, promising double the energy density and eliminating the catastrophic fire hazards of liquid electrolytes. However, discovering solid electrolytes with high ionic conductivity ($\sigma > 10^{-3}\text{ S/cm}$) has historically been crippled by two barriers:
1. **The Computational Bottleneck:** Density Functional Theory (DFT) Nudged Elastic Band (NEB) simulations require weeks of supercomputing time per crystal.
2. **The DFT-to-Experiment Reality Gap:** Ideal single-crystal DFT calculations fail to reflect experimental polycrystallinity, grain boundary impedance, channel compaction pinching, and temperature-dependent prefactors.

**IonCast** solves this by establishing a **Physics-Informed Machine Learning (PIML)** suite that simultaneously predicts both fundamental Arrhenius parameters:
$$\sigma(T) = \frac{A}{T} \exp\left(-\frac{E_a}{k_B T}\right) \iff \log_{10}(\sigma T) = \log_{10}(A) - \frac{E_a}{\ln(10) k_B T}$$
By decoupling activation energy ($E_a$) and vibrational prefactor ($\log_{10} A$), and applying empirical domain adaptation (the OBLiEx corrector), IonCast screens solid electrolytes in sub-second inference with benchmark $R^2$ scores up to **+0.9387** across experimental materials.

---

## 🏛️ The Four-Tier Surrogate Architecture

The architecture is categorized into the **Core Patented Invention** and **Next-Generation Upgraded Versions**:

### 🛡️ Core Patented Models (Patent Published u/s 11A)
* **Model 2 (V5 Base Surrogate):** Decouples the Arrhenius equation by predicting DFT activation energy ($E_a$) and vibrational prefactor ($\log_{10} A$) independently, using the 4-stage **Feature-Correlation Accommodation Algorithm (FCAA)** to compress 343 descriptors to 80 orthogonal features.
* **Model 3 (V6 OBLiEx Domain Adaptation Corrector):** Learns the empirical residual ($\Delta = \log_{10} \sigma_{\text{exp}} - \log_{10} \sigma_{\text{base}}$) to bridge the reality gap between ideal single-crystal DFT and polycrystalline experimental pellets (grain boundary resistance & channel pinching).

### 🚀 Next-Generation Upgraded Versions
* **Model 1 (V4 CIF-Free PIML - Upgraded Tier 1):** Zero-CIF initial chemical formula screening tool using Pearson Hard-Soft Acid-Base (HSAB) polarizability and Pauling electronegativity contrast, validated on 971 experimental materials.
* **Model 4 (V8 Pure ML Geometric Pipeline - Upgraded Tier 4):** High-resolution microscopic Voronoi bottleneck ($CN_{\min}$ transition rings, polyhedral distortion) and Larsen 3D percolation graph analysis, validated across 9,877 NEB simulation barriers.

| Tier & Status | Model Name | Input Required | Target Output | Primary Algorithm | Cross-Val $R^2$ | MAE Metric |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| **PATENT CORE** | **Model 2 (V5)**<br/>Base Surrogate | CIF + Materials Project data | DFT $E_a\text{ (eV)} + \log_{10} A$ | FCAA + Stacking Meta-Ensemble | **+0.8229** | 0.1872 eV |
| **PATENT CORE** | **Model 3 (V6)**<br/>OBLiEx Corrector | CIF + Baseline Prediction | Exp. Residual $\Delta\text{ (log10)}$ | LightGBM Gradient Boosting | **+0.9387** | 0.4843 log orders |
| **UPGRADED** | **Model 1 (V4)**<br/>CIF-Free PIML | Chemical formula only (e.g. `Li10GeP2S12`) | Exp. $\log_{10} \sigma_{300\text{K}}$ | ExtraTrees Regressor (300 trees) | **+0.5382** | 0.9033 log orders |
| **UPGRADED** | **Model 4 (V8)**<br/>Pure ML Geometric | 3D CIF Coordinates $(x,y,z)$ | DFT Min Barrier $E_a\text{ (eV)}$ | Voronoi + ExtraTrees (100 trees) | **+0.7902** | 0.1210 eV |

---

## 🔬 Core Physics & Feature Engineering

1. **Voronoi Bottleneck Coordination (`li_cn_min`):** Evaluated via `pymatgen.analysis.local_env.CrystalNN`. Calculates the minimum coordination number around lithium along the hopping pathway, directly capturing the transition-state electrostatic barrier.
2. **Topological Percolation Dimensionality (`li_dim`):** Constructs a periodic graph of the lithium sublattice within a $4.0\text{ \AA}$ cutoff to determine migration network connectivity (1D channels vs. 2D planes vs. 3D isotropic networks).
3. **Feature-Correlation Accommodation Algorithm (FCAA):** A 4-stage mathematical reduction reducing 343 thermodynamic, electronic, and elastic descriptors to 80 orthogonal features, eliminating multicollinearity ($|r| > 0.85$).
4. **Pearson Hard-Soft Acid-Base (HSAB) Polarizability:** Handcrafted CIF-free features quantifying soft, polarizable anions ($\text{S}^{2-}, \text{Cl}^-, \text{Br}^-, \text{I}^-$) versus hard electrostatic traps ($\text{O}^{2-}, \text{F}^-$) and electronegativity contrast ($\Delta\chi = \chi_{\text{anion}} - 0.98$).
5. **Experimental Pellet Anisotropy & Symmetry:** Uses $c$-axis compression parameters and space group symmetries (#230 cubic vs #14 monoclinic) to correct for grain boundary resistance in laboratory impedance pellets.

---

## 🛠️ Tools and Technologies Learned and Used

* **Programming Languages:** Python 3.11 / 3.13, PowerShell, Bash, C/C++ (Pymatgen Voronoi Cython backends).
* **Materials Informatics & Crystallography:** Pymatgen (`Structure`, `CrystalNN`, `SpacegroupAnalyzer`, `StructureGraph`), Materials Project REST API, Shannon ionic radius indices, Magpie elemental representations.
* **Machine Learning & Data Science:** Scikit-Learn (`ExtraTreesRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, `Pipeline`, `KFold`), LightGBM (`LGBMRegressor`), NumPy, SciPy, Pandas, Joblib.
* **Optimization & Validation Methodologies:** 4-stage FCAA dimensionality reduction, Out-Of-Fold (OOF) 5-fold and 10-fold cross-validation, Residual Delta modeling ($\Delta = \text{True} - \text{Base}$).
* **Documentation & Reproducibility:** Jupyter Notebooks (`nbconvert`), Git & GitHub, ReportLab & Python-Docx (automated PDF/DOCX synthesis), KaTeX/LaTeX equations.

---

## 🚀 Quick Start Guide

### 1. Installation & Environment Setup

```bash
# Clone the repository
git clone https://github.com/Solid-State-Batteries/Ionic-Conductivity-Surrogate.git
cd "Surroggative modesl"

# Create and activate a Python virtual environment
python -m venv .venv
source .venv/bin/activate       # On Linux/macOS
# or: .venv\Scripts\activate    # On Windows PowerShell

# Install required dependencies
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

To retrain all four models and verify zero fake data:
```bash
# Execute master retrain notebook headlessly
jupyter nbconvert --to notebook --execute IonCast_Master_Full_Retrain_All_Models.ipynb --output executed_retrain.ipynb
```

---

## 📊 Experimental Benchmarking & Validation

All models were retrained from scratch and rigorously cross-validated on clean, audited datasets with **zero synthetic or placeholder data**:

```
Model 1 (V4): 10-Fold CV on 971 Paper Materials
  • Cross-Validated R² Score   : +0.5382
  • Mean Absolute Error (MAE)  : 0.9033 log orders
  • Within 1.0 log order       : 72.5% of materials

Model 2 (V5): 5-Fold CV on 1,027 Materials Project Compounds
  • Cross-Validated R² Score   : +0.8229
  • Mean Absolute Error (MAE)  : 0.1872 eV (Chemical accuracy: ~2.7 kcal/mol)
  • Vibrational Prefactor log10 A: 5.04 (A = 1.11 x 10^5 S/cm)

Model 3 (V6): 5-Fold CV on 292 OBLiEx Experimental Pellets
  • Cross-Validated R² Score   : +0.9387
  • Mean Absolute Error (MAE)  : 0.4843 log orders

Model 4 (V8): 5-Fold CV on 9,877 NEB DFT Simulation Barriers
  • Cross-Validated R² Score   : +0.7902
  • Mean Absolute Error (MAE)  : 0.1210 eV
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
│   ├── 02_model_v5_base_surrogate/                 # Tier 2: Base Surrogate (343->80 FCAA)
│   │   ├── artifacts/ (v5_meta_model.pkl, v5_fcaa_features.json, v5_model2_A.pkl)
│   │   ├── train.py & predict.py
│   ├── 03_model_v6_obliex_corrector/               # Tier 3: OBLiEx Domain Adaptation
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

## ⚖️ Patent Traceability & Intellectual Property

* **Title:** System and Method for Screening Crystalline Materials Using Dual Parameter Ionic Conductivity Prediction
* **Application Classification:** Computer Science / Materials Informatics
* **Status:** Filed 09/07/2026, Published 10/07/2026 under Section 11A.
* **Core Claims:** Decoupled dual-parameter Arrhenius regression ($E_a$ and $\log_{10} A$), FCAA 4-stage collinearity accommodation, topological graph percolation dimensionality (`li_dim`), and empirical domain adaptation feedback loops.

---

## 👥 Authors & Team Information

* **Team Name:** Solid State Batteries
* **Project Review Submission Link:** [Google Drive Shared Folder](https://drive.google.com/drive/folders/14gKg7GIL3hMllnTtsIy8MNBe9AjpYJym?usp=sharing)
* **Date of Submission:** November 26, 2026
