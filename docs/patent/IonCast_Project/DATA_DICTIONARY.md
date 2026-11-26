# 📊 IonCast Data Dictionary

This schema dictionary specifies all raw data, processed feature, prediction target, and ranking metric columns across the datasets in `01_raw_data/csv/` and outputs in `08_predictions/`.

---

## 1. Raw Datasets (`lithium_dataset_full_cleaned.csv` & `Obliex.csv`)

| Column Name | Data Type | Physical Units | Description | Transformation / Source | Used By |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `material_id` / `sample_id` | String | Unitless | Unique identifier (e.g. `mp-1001069` or `obliex_001`) | Materials Project / ICSD accession | Global sample tracking & traceability |
| `formula` / `pretty_formula` | String | Unitless | Chemical formula of solid electrolyte | Parsed from CIF structure | Compositional feature extractor |
| `spacegroup_number` / `space_group` | Integer | Unitless | International space group number (1 to 230) | Parsed via `pymatgen` symmetry analyzer | Structural symmetry feature family |
| `volume` | Float | Å³ | Unit cell volume | Extracted from lattice parameters ($a, b, c, \alpha, \beta, \gamma$) | Volume per atom & log volume features |
| `density` | Float | g/cm³ | Mass density of material | Calculated from unit cell mass / volume | Density descriptors & mechanical proxies |
| `n_atoms` / `num_atoms` | Integer | Unitless | Number of atoms in unit cell | CIF site counting | Compositional normalizer |
| `band_gap` | Float | eV | DFT electronic band gap | Materials Project calculation | Electronic stability feature family |
| `formation_energy_per_atom` | Float | eV/atom | DFT formation energy per atom | Materials Project calculation | Thermodynamic stability feature family |
| `energy_above_hull` | Float | eV/atom | Phase stability distance above convex hull | Materials Project convex hull analysis | Thermodynamic stability & HES metric |
| `K_GPa` | Float | GPa | Bulk modulus | Voigt-Reuss-Hill average DFT elastic tensor | Mechanical stiffness & Pugh ratio |
| `G_GPa` | Float | GPa | Shear modulus | Voigt-Reuss-Hill average DFT elastic tensor | Ductility & mechanical stability (K/G) |
| `poisson_ratio` | Float | Unitless | Poisson ratio | Derived from K and G: $(3K - 2G) / (2(3K + G))$ | Mechanical ductility features |
| `activation_energy` / `Ea` | Float | eV | Barrier energy for Li-ion hopping | Experimental measurement / DFT NEB target | Model 1 Target Variable |
| `pre_exponential_factor` / `log_A` | Float | $\log_{10}(\text{S}\cdot\text{K/cm})$ | Arrhenius pre-exponential factor | Experimental measurement target | Model 2 Target Variable |

---

## 2. Calculated Prediction & Ranking Outputs (`08_predictions/`)

| Column Name | Data Type | Physical Units | Calculation / Formula | Source Code Location | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pred_Ea` | Float | eV | Output of Stacked Meta-Model | `05_models/ensembles/v5_meta_model.pkl` | Predicted activation energy barrier |
| `pred_log_A` | Float | $\log_{10}(\text{S}\cdot\text{K/cm})$ | Output of LightGBM Model 2 | `05_models/pre_exponential_factor/v5_model2_A.pkl` | Predicted pre-exponential factor |
| `sigma_300K` | Float | mS/cm | $(10^{\text{pred\_log\_A}} / 300) \cdot \exp(-\text{pred\_Ea} / (k_B \cdot 300))$ | `06_physics/arrhenius/` | Arrhenius ionic conductivity at 300K |
| `sigma_600K` | Float | mS/cm | $(10^{\text{pred\_log\_A}} / 600) \cdot \exp(-\text{pred\_Ea} / (k_B \cdot 600))$ | `06_physics/arrhenius/` | Arrhenius ionic conductivity at 600K |
| `HES_score` | Float | Unitless | $(\text{formation\_energy} / \text{hull}) \cdot (K / G)$ | `07_ranking/candidate_ranking/` | High Energy Stability metric |
| `DRF_score` | Float | Unitless | $\exp(-\text{pred\_Ea} / (k_B \cdot 300))$ | `07_ranking/candidate_ranking/` | Diffusion Rate Factor metric |
| `TEF_score` | Float | Unitless | $\sigma_{300K} / (1.0 + \text{electronic\_band\_gap\_proxy})$ | `07_ranking/candidate_ranking/` | Transport Efficiency Factor metric |
| `TFI_rank` | Integer | Unitless | Weighted sum sorting of HES, DRF, TEF | `07_ranking/candidate_ranking/` | Final candidate transport priority rank |
