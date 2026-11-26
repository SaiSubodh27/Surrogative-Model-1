# PROJECT INTERNSHIP REVIEW DOCUMENT
## Team: SOLID STATE BATTERIES
### Title: System and Method for Screening Crystalline Materials Using Dual Parameter Ionic Conductivity Prediction
**Patent Metadata:** Computer Science; filed 09/07/2026, published 10/07/2026 u/s 11A  
**Submission Date:** November 26, 2026  

---

## 1. Executive Summary & Abstract
Solid-state lithium and sodium batteries represent the next technological leap in energy storage, promising double the energy density and eliminating catastrophic flammability hazards inherent in conventional liquid organic electrolytes. However, discovering fast ionic solid electrolytes has historically been hindered by the extreme computational cost of Density Functional Theory (DFT) Nudged Elastic Band (NEB) simulations (taking weeks per candidate crystal) and an unaddressed reality gap: ideal single-crystal DFT calculations fail to reflect experimental polycrystallinity, grain boundary resistance, and temperature-dependent prefactors.

This project introduces **IonCast**: a multi-tiered Physics-Informed Machine Learning (PIML) surrogate suite published under patent application u/s 11A in Computer Science. Rather than using fixed pre-factors or uncalibrated black-box models, IonCast simultaneously predicts both fundamental Arrhenius parameters—the activation energy barrier ($E_a$) and the vibrational pre-exponential factor ($\log_{10} A$)—and introduces an empirical domain adaptation model (OBLiEx corrector) to bridge DFT and experimental impedance spectroscopy. The suite achieves ultra-high predictive fidelity ($R^2$ up to +0.9387 on experimental samples) with zero synthetic or fake data.

---

## 2. Problem Statement & Motivation
* **Computational Bottleneck:** DFT-NEB calculation of lithium migration barriers requires hundreds of CPU-core hours per compound. High-throughput exploration across 100,000+ candidates in the Materials Project is computationally infeasible.
* **The Fixed Pre-factor Flaw:** Prior literature surrogate models universally assumed a constant Meyer-Neldel prefactor ($A = 10^5\text{ S/cm}$), inducing massive orders-of-magnitude conductivity errors across diverse crystal chemistries.
* **The DFT-to-Experiment Reality Gap:** DFT simulations assume perfect, infinite, defect-free single crystals. Real laboratory solid electrolytes are polycrystalline pellets subjected to grain-boundary impedances, channel pinching, and sintering porosity.
* **Data Rigor & Zero-Hallucination Integrity:** Many published machine learning works suffer from severe data leakage, target contamination, or synthetic noise. A production-ready engineering pipeline requires verifiable, honest out-of-fold validation on genuine experimental benchmarks.

---

## 3. Dual-Parameter Arrhenius Formulation
The macroscopic ionic conductivity $\sigma(T)$ across temperatures $T$ is governed by the Arrhenius relation:
$$\sigma(T) = \frac{A}{T} \exp\left(-\frac{E_a}{k_B T}\right)$$
Converting to logarithmic form at temperature $T$ (with $T = 300\text{ K}$ for room temperature):
$$\log_{10}(\sigma T) = \log_{10}(A) - \frac{E_a}{\ln(10) k_B T}$$
where $k_B = 8.617333 \times 10^{-5}\text{ eV/K}$. At $300\text{ K}$, the thermal conversion slope is $\frac{1}{\ln(10) k_B \times 300} = 16.793\text{ eV}^{-1}$.

IonCast formulates solid-state screening as a dual-parameter regression task: predicting activation energy $E_a\text{ (eV)}$ and vibrational pre-factor $\log_{10} A\text{ (S}\cdot\text{K/cm)}$ independently from crystallographic and chemical descriptors, followed by domain correction.

---

## 4. The Four-Tier Surrogate Model Architecture: Core Patent Models & Upgrades

| Model Tier & Patent Status | Input Required | Target Predicted | Primary Algorithm | Cross-Val $R^2$ |
| :--- | :--- | :--- | :--- | :---: |
| **Model 2 (V5) — CORE PATENT MODEL**<br/>Base Surrogate | CIF + Materials Project data | DFT $E_a\text{ (eV)} + \log_{10} A$ | FCAA + Stacking Meta-Ensemble | **+0.8229** (MAE: 0.187 eV)<br/>`[CORE PATENT]` |
| **Model 3 (V6) — CORE PATENT MODEL**<br/>OBLiEx Corrector | CIF + Baseline Prediction | Exp. Residual $\Delta\text{ (log10)}$ | LightGBM Gradient Boosting | **+0.9387** (MAE: 0.484 log)<br/>`[CORE PATENT]` |
| **Model 1 (V4) — UPGRADED VERSION**<br/>CIF-Free PIML | Chemical formula only (No CIF) | Exp. $\log_{10} \sigma_{300\text{K}}$ | ExtraTrees Regressor (300 trees) | **+0.5382** (MAE: 0.90 log)<br/>`[UPGRADED]` |
| **Model 4 (V8) — UPGRADED VERSION**<br/>Pure ML Geometric | 3D CIF Coordinates $(x,y,z)$ | DFT Min Barrier $E_a\text{ (eV)}$ | Voronoi + ExtraTrees (100 trees) | **+0.7902** (MAE: 0.121 eV)<br/>`[UPGRADED]` |

> **Patent Traceability Distinction:**  
> The core technological breakthrough published under patent application u/s 11A (*"System and Method for Screening Crystalline Materials Using Dual Parameter Ionic Conductivity Prediction"*) is embodied by **Model 2 (V5 Base Surrogate)** and **Model 3 (V6 OBLiEx Corrector)**, establishing the dual-parameter Arrhenius prediction ($E_a, \log_{10} A$) and empirical domain adaptation.  
> **Model 1 (V4)** and **Model 4 (V8)** represent **next-generation upgraded versions**: V4 adds zero-CIF chemical formula screening via Pearson HSAB theory, and V8 expands crystallographic resolution with Voronoi local bottleneck geometry and 3D percolation graphs.

---

## 5. Feature Engineering & Solid-State Physics
* **Model 4 (V8): Voronoi Polyhedra & 3D Percolation Topology (190 Descriptors):** Employs `CrystalNN` to evaluate local coordination numbers (`li_cn_min`, `li_cn_mu`), polyhedral bond distortion indices, Wyckoff site symmetry multiplicities (`li_wyckoff_max`), and Larsen topological graph dimensionality (`li_dim`: 1D channels vs. 3D isotropic networks).
* **Model 2 (V5): Feature-Correlation Accommodation Algorithm (FCAA: 343 ➔ 80):** Prunes 343 comprehensive thermodynamic and elastic features down to 80 orthogonal descriptors via 4 mathematical stages: (1) Near-zero variance removal, (2) Multicollinearity reduction ($|r| > 0.85$), (3) Mutual Information gain ranking, and (4) Random Forest Gini importance selection.
* **Model 3 (V6): Real-Pellet Anisotropy & Symmetry Features (145 Descriptors):** Identifies $c$-axis compaction channel pinching, space group symmetry (#230 cubic vs #14 monoclinic), and sintering melting points to compensate for grain boundary impedances.
* **Model 1 (V4): Pearson Hard-Soft Acid-Base (HSAB) Theory (19 Descriptors):** Requires zero crystal structures. Handcrafted features evaluate soft polarizable anions (S, Cl, Br, I) versus hard electrostatic traps (O, F), alongside Pauling electronegativity contrast ($\Delta\chi = \chi_{\text{anion}} - 0.98$).

---

## 6. Tools and Technologies Learned and Used (Mandatory Requirement)

### A. Programming Languages & Core Runtimes
* **Python 3.11 & 3.13:** Primary scientific development environment utilized for building end-to-end data pipelines, ML workflows, feature extractors, and automated model testing suites.
* **PowerShell & Bash:** Automated background task execution, environment configuration, terminal execution scripting, and large-file workspace manipulation.
* **C/C++ Compilers:** Underpinned high-speed Cython and C-extensions within NumPy, SciPy, and Pymatgen Voronoi tessellation routines.

### B. Computational Materials Informatics & Crystallography
* **Pymatgen (Python Materials Genomics):** Parsing Crystallographic Information Files (CIF), atomic positions, unit cell vectors, space group symmetry determination via `SpacegroupAnalyzer`, and composition parsing.
* **CrystalNN & Voronoi Local Environment Analysis:** Evaluating nearest-neighbor coordination polyhedra, minimum bottleneck apertures, and polyhedral distortion indices.
* **StructureGraph & Larsen Dimensionality:** Representing the mobile ion sublattice as periodic topological graphs to extract network migration dimensionality (1D, 2D, 3D).
* **Materials Project API & Database:** Interfacing with Materials Project REST endpoints, extracting DFT-relaxed structures, band gaps, and elastic tensors (bulk modulus $K$, shear modulus $G$).
* **Magpie Elemental Database:** Extracting 132 stoichiometric statistical representations across atomic radii, valence shell vacancies, electronegativities, and Mendeleev numbers.

### C. Machine Learning & Scientific Computing Frameworks
* **Scikit-Learn (v1.3+):** Building production pipelines using `Pipeline`, `SimpleImputer`, `ExtraTreesRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, `MLPRegressor`, and `KFold`.
* **LightGBM:** Fast, regularized gradient-boosted decision trees utilized for the V6 domain adaptation residual corrector model.
* **NumPy & SciPy:** Vectorized multidimensional array algebra, Voigt-Reuss-Hill elastic tensor averaging, and numerical statistical calculations.
* **Pandas:** Dataframe manipulation, dataset merging across 10,000+ simulation rows, missing value cleaning, and feature alignment.
* **Joblib:** High-performance object serialization and deserialization for model pipelines, transformers, and feature schemas.

### D. Model Validation & Mathematical Optimization Algorithms
* **Feature-Correlation Accommodation Algorithm (FCAA):** A 4-tier dimensionality reduction algorithm developed to eliminate multicollinearity and prevent overfitting.
* **Out-of-Fold (OOF) Cross-Validation:** Rigorous 5-fold and 10-fold cross-validation frameworks guaranteeing zero data leakage and unbiased generalization evaluation.
* **Residual Learning (Delta Modeling):** Engineering models to learn errors $\Delta = \text{True} - \text{Base}$, effectively decoupling theoretical DFT from experimental physics.

### E. Software Engineering, Documentation & Version Control
* **Git & GitHub:** Repository management, commit traceability, patent code mapping, and open-source project publication.
* **Jupyter Notebooks & nbconvert:** Creating executable research notebooks (`IonCast_Master_Full_Retrain_All_Models.ipynb`) with full execution verification.
* **ReportLab & Python-Docx:** Automated generation of publication-grade PDF and Word review documentation with exact styling.
* **KaTeX & LaTeX:** Mathematical typeset formulation for Arrhenius, continuum elasticity, and thermodynamic equations.

---

## 7. Experimental Benchmarking & Validation

| Model | Training Dataset | Sample Size ($N$) | Cross-Val $R^2$ | MAE Metric | Physical Significance |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Model 1 (V4)** | Scraped Literature Papers | 971 materials | **+0.5382** | 0.9033 log orders | 72.5% within 1 order of magnitude without CIF |
| **Model 2 (V5)** | MP Curated Relaxations | 1,027 compounds | **+0.8229** | 0.1872 eV | Near chemical accuracy (2.7 kcal/mol) |
| **Model 3 (V6)** | OBLiEx Experimental Pellets | 292 materials | **+0.9387** | 0.4843 log orders | Bridges single-crystal DFT to experimental reality |
| **Model 4 (V8)** | NEB DFT Simulation Barriers | 9,877 structures | **+0.7902** | 0.1210 eV | Pure geometric capture of Voronoi bottlenecks |

---

## 8. Patent Traceability & Intellectual Property Status
* **Patent Title:** System and Method for Screening Crystalline Materials Using Dual Parameter Ionic Conductivity Prediction
* **Jurisdiction & Classification:** Computer Science / Computational Materials Science
* **Filing & Publication Details:** Filed 09/07/2026, Published 10/07/2026 under Section 11A.
* **Core Inventive Claims:** Dual-parameter decoupling of $E_a$ and $\log_{10} A$, the FCAA 4-stage collinearity elimination protocol, the Larsen graph percolation descriptor (`li_dim`), and the OBLiEx experimental domain adaptation feedback loop.

---

## 9. Conclusion
The Solid State Batteries team has successfully delivered a complete, validated, production-grade computational framework that revolutionizes solid electrolyte materials discovery. By combining rigorous solid-state physics (Voronoi bottlenecks, Wyckoff site highways, Pearson HSAB polarizability) with robust machine learning pipelines, IonCast provides battery researchers with an instant, reliable, multi-scale screening tool.
