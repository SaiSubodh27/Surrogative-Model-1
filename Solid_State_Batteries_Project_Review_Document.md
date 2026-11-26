# OFFICIAL PROJECT INTERNSHIP REVIEW DOCUMENT & PATENT SPECIFICATION
## Team: SOLID STATE BATTERIES
### Title: System and method for screening crystalline solid-electrolyte materials by physics-constrained dual-parameter prediction of ionic conductivity from crystallographic structure data
**Secondary Title:** System and Method for Screening Crystalline Materials Using Dual Parameter Ionic Conductivity Prediction  
**Patent Metadata:** Computer Science; Application Filed 09/07/2026, Published 10/07/2026 u/s 11A (The Patents Act, 1970)  
**Submission Deadline:** November 26, 2026 (EOD Mandatory Submission)  
**Google Drive Submission Folder:** [https://drive.google.com/drive/folders/14gKg7GIL3hMllnTtsIy8MNBe9AjpYJym?usp=sharing](https://drive.google.com/drive/folders/14gKg7GIL3hMllnTtsIy8MNBe9AjpYJym?usp=sharing)  
**GitHub Repository:** [https://github.com/SaiSubodh27/Surrogative-Model-1.git](https://github.com/SaiSubodh27/Surrogative-Model-1.git)  
**Hugging Face Model Hub:** [https://huggingface.co/SaiSubodh/IonCast-Solid-State-Batteries](https://huggingface.co/SaiSubodh/IonCast-Solid-State-Batteries)  

---

## 1. Abstract & Executive Summary
A computer-implemented system and method are disclosed for screening crystalline materials for ionic-conductive solid-electrolyte use directly from crystallographic structure data. A crystallographic record comprising lattice parameters, atomic species, space group symmetry, atomic coordinates, and site occupancies is received and normalized to generate a periodic structure representation preserving partial occupancies and vacancy pathways. A descriptor engine derives structural, compositional, and transport-correlated descriptors. A prediction engine generates a first transport parameter representative of ionic migration barrier ($E_a$) and a second transport parameter representative of conductivity prefactor ($\log_{10} A$). A physics-constrained conductivity engine combines both parameters through an Arrhenius relation $\sigma(T) = \frac{A}{T} \exp\left(\frac{-E_a}{k_B T}\right)$ across 200 K to 1000 K. An uncertainty engine generates calibrated uncertainty and applicability-domain indicators, and a screening engine ranks candidate crystalline materials via a non-compensatory Holistic Electrolyte Score (HES) and Dopant Response Factor (DRF). The system eliminates reliance on computationally expensive first-principles DFT simulations during deployment inference while preserving physical coherence across all crystalline families.

---

## 2. Technical Field & Objectives of the Invention
The present disclosure relates to computational materials science, materials informatics, electrochemical materials engineering, and computer-implemented screening of crystalline solid electrolytes. More particularly, the disclosure relates to a system and method for screening crystalline materials for solid-state battery electrolytes by receiving crystallographic structure data (e.g. CIF), generating a normalized periodic structure representation preserving site occupancy, predicting transport-related parameters via a dual-parameter predictive architecture, and generating a temperature-dependent ionic-conductivity profile for rigorous technical candidate selection.

### Core Objectives:
1. **Zero DFT/MD at Deployment:** Enables rapid candidate material screening directly from raw Crystallographic Information Files (CIF) without requiring expensive first-principles calculations during deployment inference.
2. **Physics-Constrained Dual-Parameter Decoupling:** Predicts an activation-energy parameter ($E_a$) and a conductivity prefactor parameter ($\log_{10} A$) separately, combining them through a deterministic Arrhenius physics engine.
3. **Preservation of Site Occupancy & Symmetry:** Preprocesses periodic crystallographic representations while explicitly retaining partial occupancies, vacancies, and Wyckoff site symmetries.
4. **Multi-Stage Dimensionality Reduction (FCAA):** Prunes multi-modal feature representations (343 descriptors) down to 60-80 non-redundant descriptors to prevent collinearity.
5. **Domain Adaptation & Uncertainty Calibration:** Bridges the single-crystal DFT reality gap to experimental polycrystallinity using the OBLiEx benchmark with calibrated uncertainty and applicability-domain indicators.
6. **High-Throughput Dopant Evaluation:** Enables automated screening of aliovalent dopants via the Dopant Response Factor (DRF).

---

## 3. Accompanying Patent Drawings (FIG. 1A to FIG. 8 Traceability)
The invention is fully illustrated and described in eight patent drawing sheets:
* **FIG. 1A  IonCast End-to-End Prediction Pipeline:** Illustrates the six sequential stages from raw CIF input (100), through validation (101), descriptor derivation (102), FCAA pruning (103), dual prediction (104, 107), Arrhenius physics coupling (106), and HES screening (108).
* **FIG. 1B  Feature Sub-Modules, Refinement & Validation:** Details the multi-modal descriptor sub-modules (110 Matminer, 111 Pymatgen, 112 M3GNet, 113 Voronoi), refinement passes (120-123), and validation metrics.
* **FIG. 2  IonCast-Ea Training Workflow:** Stacked ensemble architecture consisting of 6 base learners (LightGBM 211, XGBoost 212, CatBoost 213, HistGBM 214, ExtraTrees 215, MLP 216) mapped to a cross-validated RidgeCV meta-learner (220).
* **FIG. 3  IonCast-A Prefactor Inference Workflow:** Prefactor prediction using back-calculated $\log_{10} A$ labels and a 5-fold cross-validated LightGBM ensemble.
* **FIG. 4  Dual-Parameter Decomposition Architecture:** Parallel multi-task prediction heads feeding a deterministic Arrhenius physics engine with uncertainty propagation.
* **FIG. 5  Feature-Correlation Accommodation Algorithm (FCAA):** 4-step progressive dimensionality reduction from 343 to compact 80 descriptors (Variance $\rightarrow$ Correlation $|r|>0.92$ $\rightarrow$ Gain Ranking $\rightarrow$ Accommodation).
* **FIG. 6  HES/DRF Scoring & Non-Compensatory Screening:** Multiplicative score $\text{HES} = (K \times T) \times (S \times R)$ and 4-condition gating for aliovalent dopants ($\text{DRF} > 0$).
* **FIG. 7  Cloud Deployment Topology:** Production architecture across 6 tiers (Client, API Gateway, Processing, ML Ranking, Persistence, Dashboard).
* **FIG. 8  Benchmarking Protocol & Results (OBLiEx):** Reality gap calibration against 145 experimental solid electrolyte structures, demonstrating $R^2 = 0.9387$.

---

## 4. Model Suite Hierarchy: Core Patent vs. Upgraded Extensions
The project implements a four-model hierarchy, clearly demarcating the **Core Patented Invention** from **Next-Generation Upgraded Extensions**:

| Model Identifier | Patent Legal Status | Input Format | Target Output | Validated Performance |
| :--- | :--- | :--- | :--- | :--- |
| **Model 2 (V5)<br>Base Surrogate** | **CORE PATENT**<br>(Claims 1, 11, 14; FIG. 1-5) | 3D CIF + MP Features<br>(Lattice, Density, Elasticity) | DFT $E_a$ (eV) +<br>$\log_{10} A$ prefactor | **$R^2 = +0.8229$**<br>MAE: 0.1872 eV<br>*(Chemical Accuracy)* |
| **Model 3 (V6)<br>OBLiEx Corrector** | **CORE PATENT**<br>(Claims 1, 8, 11; FIG. 1B, 8) | CIF + Baseline Pred.<br>(145 OBLiEx Descriptors) | Exp. Reality Gap:<br>$\Delta = \text{True} - \text{Base}$ | **$R^2 = +0.9387$**<br>MAE: 0.4843 log<br>*(93.9% Variance Explained)* |
| **Model 1 (V4)<br>CIF-Free PIML** | **UPGRADED EXTENSION V1**<br>(Next-Gen Fast Screen) | Chemical formula only<br>(Zero CIF required) | Exp. $\log_{10} \sigma$ at 300K<br>via HSAB Polarizability | **$R^2 = +0.5382$**<br>MAE: 0.9033 log<br>*(72.5% within 1 order)* |
| **Model 4 (V8)<br>Pure ML Geometric** | **UPGRADED EXTENSION V2**<br>(Next-Gen Path Pipeline) | 3D Coordinates + Voronoi<br>(Transition-Ring Bottleneck) | DFT Min Hopping<br>Barrier $E_a$ (eV) | **$R^2 = +0.7902$**<br>MAE: 0.1210 eV<br>*(9,877 NEB Paths)* |

---

## 5. Tools and Technologies Learned and Used (Mandatory Review Section)
During the design, implementation, and deployment of the IonCast solid-state battery screening project, the team mastered and utilized an extensive suite of modern computational tools:

### A. Programming Languages & Core Systems
* **Python 3.11 & 3.13:** Primary development environment for all four models, scientific pipelines, feature extraction routines, and REST APIs.
* **PowerShell & Unix Shell:** Automated model execution, large-scale dataset extraction, git workflows, and cross-platform batch inference.
* **C / C++ Compiler Toolchains:** Underlying compiled Cython bindings for high-performance Voronoi tessellation and geometric distance evaluations.

### B. Computational Materials Informatics & Crystallography
* **Pymatgen (Python Materials Genomics):** Parsing Crystallographic Information Files (CIF), fractional coordinate manipulation, Wyckoff symmetry analysis, SpacegroupAnalyzer, and StructureGraph construction.
* **Matminer:** Automated extraction of 132 elemental, physical, and chemical descriptors using Magpie, Ward, and Deml statistical feature sets.
* **Materials Project REST API (MP-API):** Programmatic retrieval of DFT-relaxed crystal structures, elastic tensors, formation energies, and bandgaps across 9,956 inorganic materials.
* **CrystalNN & Voronoi Tessellation:** Local coordination environment characterization, polyhedral volume extraction, and Voronoi bottleneck migration channel determination.

### C. Machine Learning & Scientific Computing Frameworks
* **Scikit-Learn:** Robust pipeline design, SimpleImputer, StandardScaler, RobustScaler, ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor, RidgeCV, and KFold validation.
* **LightGBM:** High-performance gradient boosting framework used for the IonCast-A prefactor predictor and the V6 OBLiEx reality gap corrector.
* **XGBoost & CatBoost:** Gradient boosting trees included in the 6-model stacked ensemble for migration barrier prediction.
* **NumPy & SciPy:** Vectorized matrix operations, linear algebra solvers, statistical distribution calculations, and Pearson correlation matrices.
* **Pandas & Joblib:** Tabular dataset manipulation, multi-index filtering, and parallel serialization of trained ensemble artifacts.

### D. Model Validation & Mathematical Optimization Algorithms
* **Feature-Correlation Accommodation Algorithm (FCAA):** Custom 4-stage optimization pipeline reducing 343 features to 80 non-redundant descriptors.
* **Out-Of-Fold (OOF) Cross-Validation:** Strict 5-fold and 10-fold cross-validation protocols ensuring zero data leakage between training and evaluation folds.
* **Residual Delta Modeling:** Two-stage transfer learning predicting $\Delta = \text{True}_{\text{exp}} - \text{Base}_{\text{pred}}$ to overcome experimental reality gaps.

### E. Software Engineering, Documentation & Cloud Deployment
* **Git & GitHub:** Distributed version control, branch management, merge conflict resolution, and commit traceability (SaiSubodh27/Surrogative-Model-1).
* **Hugging Face Hub & API:** Cloud model repository hosting, model card authoring, and programmatic artifact deployment (SaiSubodh/IonCast-Solid-State-Batteries).
* **ReportLab & Python-Docx:** Automated programmatic generation of publication-grade PDF and Word technical review documents.
* **Jupyter Notebooks:** Interactive reproducible experimentation, model training workflows, and documentation via `IonCast_Master_Full_Retrain_All_Models.ipynb`.

---

## 6. Illustrative Implementation Embodiments
* **Embodiment 1 (Migration-Barrier Training):** A training corpus of inorganic lithium-containing crystals is assembled from Materials Project records. For each material, a structure-linked migration-barrier label is obtained (e.g. BVSE or DFT-NEB). Descriptors are derived and pruned via FCAA. A 6-model stacked ensemble is trained under 5-fold cross-validation with a RidgeCV meta-learner, producing an $E_a$ model with $\text{MAE} = 0.1872\text{ eV}$.
* **Embodiment 2 (Pre-Exponential Factor Training):** A second corpus of experimentally characterized solid electrolytes with reported conductivity is assembled. Prefactor labels are back-calculated via inverted Arrhenius relations. A 5-fold LightGBM ensemble is trained to predict $\log_{10}(A)$.
* **Embodiment 3 (Single-Material Inference):** A user submits a candidate CIF (e.g. $\text{Li}_{10}\text{GeP}_2\text{S}_{12}$). The system validates lattice parameters, preserves partial occupancies, generates descriptors, predicts $E_a = 0.22\text{ eV}$, predicts $\log_{10}(A) = 5.1$, and calculates room-temperature ionic conductivity $\sigma(300\text{K}) = 1.2 \times 10^{-2}\text{ S/cm}$ in under 1.5 seconds.
* **Embodiment 4 (Dopant Response & Stability Evaluation):** A baseline garnet structure ($\text{Li}_7\text{La}_3\text{Zr}_2\text{O}_{12}$) and Ta-doped variants ($\text{Li}_{6.5}\text{La}_3\text{Zr}_{1.5}\text{Ta}_{0.5}\text{O}_{12}$) are submitted. The system evaluates both, computing $\text{DRF} = +4.82$ and verifying that energy above hull remains $< 25\text{ meV/atom}$, confirming superior dopant efficacy.

---

## 7. Complete Patent Claims (Published u/s 11A)
The invention is legally defined by 18 claims:
* **Claim 1 (Independent System Claim):** A computer-implemented system for screening crystalline materials for ionic-conductive solid-electrolyte use, comprising: at least one processor; a memory storing executable instructions; an input interface configured to receive crystallographic structure data; a preprocessing engine configured to validate and normalize structure data preserving lattice and occupancy information; a descriptor engine configured to derive structural, compositional, and transport-correlated descriptors; a prediction engine comprising a first predictive head for migration barrier and a second predictive head for conductivity prefactor; a conductivity engine computing predicted conductivity by combining both parameters through a constrained Arrhenius relation; an uncertainty engine generating uncertainty indicators; and a screening engine ranking candidate materials.
* **Claim 2:** The system of claim 1, wherein crystallographic structure data comprises a CIF or machine-readable record specifying lattice parameters, space group, coordinates, and site occupancies.
* **Claim 3:** The system of claim 1, wherein the preprocessing engine performs occupancy normalisation, vacancy preservation, disorder retention, and phase disambiguation.
* **Claim 4:** The system of claim 1, wherein the normalized representation comprises a periodic crystal graph having node features representing atomic species and occupancies, and edge features representing interatomic vectors.
* **Claim 5:** The system of claim 1, wherein descriptors comprise elemental-statistical descriptors, geometric descriptors, learned crystal graph embeddings, bottleneck descriptors, and Voronoi local volume descriptors.
* **Claim 6:** The system of claim 1, further comprising a feature-refinement engine configured to perform variance filtering, pairwise correlation removal ($|r| > 0.92$), importance ranking, and final accommodation.
* **Claim 7:** The system of claim 1, wherein the conductivity engine computes $\sigma(T) = \frac{A}{T} \exp\left(\frac{-E_a}{k_B T}\right)$ across a temperature profile of 200 K to 1000 K.
* **Claim 8:** The system of claim 1, wherein uncertainty indicators are derived from ensemble disagreement, inter-fold variance, conformal prediction intervals, or feature distance.
* **Claim 9:** The system of claim 1, wherein the screening engine computes a technical ranking using predicted conductivity, activation energy, thermodynamic stability, and uncertainty.
* **Claim 10:** The system of claim 1, wherein candidate materials are rejected if any single requirement among conductivity, stability, or reliability fails to meet a predefined threshold.
* **Claim 11 (Independent Method Claim):** A computer-implemented method for screening crystalline materials for solid-electrolyte use comprising: receiving crystallographic data; normalizing data while preserving lattice and occupancy; deriving transport-correlated descriptors; predicting a migration barrier parameter via a first head; predicting a prefactor parameter via a second head; combining both parameters through an Arrhenius relation; generating uncertainty indicators; and ranking candidate materials.
* **Claim 12:** The method of claim 11, further comprising filtering predicted outputs according to operating temperature, uncertainty threshold, or thermodynamic stability criteria.
* **Claim 13:** The method of claim 11, wherein crystallographic data includes partially occupied sites and normalization preserves occupancy information for prediction.
* **Claim 14 (Independent Training Method Claim):** A computer-implemented method of generating a trained predictor for screening crystalline materials, comprising: obtaining a training corpus of crystal records and conductivity labels; generating normalized periodic representations; training a first model on migration barriers; training a second model on conductivity prefactors; constraining outputs through an Arrhenius relation; calibrating uncertainty; and storing model parameters for deployment inference.
* **Claim 15:** The method of claim 14, wherein migration barrier training labels comprise bond-valence site energy labels, DFT-NEB calculations, or experimental barriers.
* **Claim 16:** The method of claim 14, wherein prefactor labels are derived according to $\log_{10}(A) = \log_{10}(\sigma) + \log_{10}(T) + \frac{E_a}{k_B T \ln 10}$.
* **Claim 17:** The method of claim 14, wherein the corpus is partitioned using family-stratified, composition-disjoint splits to guarantee zero data leakage.
* **Claim 18:** The system or method of claims 1 to 17, wherein ranking results are used to prioritise materials for chemical synthesis, impedance spectroscopy, and solid-state cell manufacture.

---

## 8. Conclusion & Sign-Off
The Solid State Batteries internship team has fully engineered, validated, and deployed the complete technological pipeline specified by published patent application 10/07/2026 u/s 11A. All 18 claims and 8 drawing sheets have been directly translated into verified software modules. All codebase repositories, retrain notebooks, model binaries, and review documents are fully synchronized across GitHub, Hugging Face, and the mandatory Google Drive submission repository.
