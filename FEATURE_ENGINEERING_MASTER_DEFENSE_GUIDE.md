# IonCast Feature Engineering & Domain Physics: Master Defense Guide

This guide is designed for technical presentations, thesis defenses, and peer reviews. It details **all feature spaces**, the **top-ranked features**, **how they are extracted**, and **what they do physically** across the four IonCast models.

---

## Executive Summary: Evolution of Feature Spaces

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                IONCAST FEATURE ARCHITECTURE                                 │
├──────────────┬──────────────────┬─────────────────┬─────────────────────────────────────────┤
│ Model        │ Input Format     │ Total Features  │ Core Domain Physics                     │
├──────────────┼──────────────────┼─────────────────┼─────────────────────────────────────────┤
│ Model 1 (V4) │ Formula String   │ 19 Descriptors  │ Pearson HSAB Polarizability & χ-Contrast│
│ Model 2 (V5) │ CIF + MaterialsP │ 343 ➔ 80 (FCAA) │ Macroscopic Thermodynamics & Elasticity │
│ Model 3 (V6) │ CIF + Exp Data   │ 145 Descriptors │ Real Pellet Anisotropy & Grain Symmetry │
│ Model 4 (V8) │ CIF Coordinates  │ 190 Descriptors │ Voronoi Polyhedra & Percolation Graphs  │
└──────────────┴──────────────────┴─────────────────┴─────────────────────────────────────────┘
```

---

## 1. Model 4 (V8): Pure ML Geometric Pipeline (190 Descriptors)

### Purpose
To predict the minimum DFT-NEB activation barrier ($E_a$ in $\text{eV}$) using **only microscopic crystal geometry**—without empirical pre-factors or composition-only shortcuts.

### Top 10 Features & Importance Ranking

| Rank | Feature Name | Gini Importance | Family | Extraction Tool / Formula |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `li_cn_min` | **0.07440** (7.44%) | Local Polyhedra | `pymatgen.analysis.local_env.CrystalNN` |
| **2** | `density` | **0.05564** (5.56%) | Lattice Packing | $\rho = \frac{\sum m_i}{N_A \cdot V_{\text{cell}}}$ |
| **3** | `li_cn_mu` | **0.05267** (5.27%) | Local Polyhedra | Voronoi solid-angle face overlap mean |
| **4** | `cif_dens_density` | **0.04290** (4.29%) | Lattice Packing | Standardized CIF crystallographic density |
| **5** | `cn_mu` | **0.04008** (4.01%) | Global Topology | Global lattice Voronoi coordination mean |
| **6** | `comp_li_fraction` | **0.03894** (3.89%) | Carrier Density | $f_{\text{Li}} = N_{\text{Li}} / N_{\text{total}}$ |
| **7** | `cn_sd` | **0.03068** (3.07%) | Lattice Distortion | Standard deviation of coordination numbers |
| **8** | `li_dim` | **0.02623** (2.62%) | Percolation Graph | Larsen et al. topological graph analysis |
| **9** | `avg_dev Row` | **0.02028** (2.03%) | Valence Inhomogeneity | Magpie periodic table row dispersion |
| **10** | `K_GPa` | **0.01750** (1.75%) | Continuum Elasticity | Voigt-Reuss-Hill bulk modulus |

---

### How We Obtain Them & Physical Interpretation

#### 1. `li_cn_min` (Minimum Lithium Coordination Number)
* **How it is obtained**: `CrystalNN` constructs a Wigner-Seitz / Voronoi polyhedron around every lithium atom. For each Li site, it calculates the coordination number ($CN$). `li_cn_min` is the minimum across all Li sites in the unit cell.
* **Physical Role**: **The Migration Bottleneck**. When an ion hops between two equilibrium cages, it must squeeze through a narrow transition window (typically a 3- or 4-coordinated anion ring). A lower minimum coordination site corresponds directly to a lower transition-state electrostatic barrier.

#### 2. `density` ($\text{g/cm}^3$)
* **How it is obtained**: Molar mass of formula divided by unit cell volume from lattice parameters:
  $$\rho = \frac{Z \cdot M_w}{N_A \cdot a \cdot b \cdot c \cdot \sqrt{1 - \cos^2\alpha - \cos^2\beta - \cos^2\gamma + 2\cos\alpha\cos\beta\cos\gamma}}$$
* **Physical Role**: **Steric Constriction**. Denser crystal lattices have narrower transport channels. To hop, the ion must push apart framework anions against high elastic resistance, increasing $E_a$.

#### 3. `li_cn_mu` (Mean Lithium Coordination Number)
* **How it is obtained**: The arithmetic mean of coordination numbers of all Li atoms in the unit cell.
* **Physical Role**: **Site Well Depth**. Distinguishes tetrahedral ($CN=4$) from octahedral ($CN=6$) sites. In close-packed lattices, tetrahedral $\text{Li}^+$ is less tightly bound than octahedral $\text{Li}^+$, enabling faster hopping.

#### 4. `li_dim` (Lithium Sublattice Percolation Dimensionality)
* **How it is obtained**:
  ```python
  sub = Structure.from_sites([s for s in struct if s.specie.symbol == "Li"])
  sg = StructureGraph.from_empty_graph(sub)
  for i in range(len(sub)):
      for nb in sub.get_neighbors(sub[i], cutoff=4.0):
          sg.add_edge(i, nb.index, to_jimage=nb.image)
  dim = get_dimensionality_larsen(sg)  # Returns 0, 1, 2, or 3
  ```
* **Physical Role**: **Defect Tolerance & Tortuosity**.
  * **1D**: Linear channels (e.g. $\text{LiFePO}_4$). A single point defect completely halts ion flow.
  * **3D**: Isotropic 3D web (e.g. LLZO Garnet, LGPS). Ions easily detour around immobile defects, lowering macroscopic activation energy.

#### 5. `K_GPa` (Bulk Modulus)
* **How it is obtained**: Voigt-Reuss-Hill averaging from DFT elastic tensor stiffness matrix:
  $$K_{\text{VRH}} = \frac{1}{2}\left[\frac{(C_{11}+C_{22}+C_{33}) + 2(C_{12}+C_{23}+C_{31})}{9} + \frac{1}{(S_{11}+S_{22}+S_{33}) + 2(S_{12}+S_{23}+S_{31})}\right]$$
* **Physical Role**: **Lattice Compliance**. In the Flynn continuum diffusion model, activation energy scales linearly with stiffness ($E_a \propto K \cdot r \cdot \Delta r^2$). Softer crystals expand easily to let the ion pass through the bottleneck ring.

---

## 2. Model 2 (V5): Base Surrogate + FCAA (343 ➔ 80 Descriptors)

### Purpose
To predict both $E_a$ and the vibrational prefactor $A$ using an extensive physicochemical profile, compressed using the **Feature-Correlation Accommodation Algorithm (FCAA)** to eliminate multicollinearity.

### Top 10 Features & Importance Ranking

| Rank | Feature Name | Mean Tree Importance | Family | Extraction Tool / Method |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `density` | **0.16812** (16.8%) | CIF Packing | Formula weight / Unit cell volume |
| **2** | `volume_per_atom` | **0.04428** (4.4%) | Free Volume | $V_{\text{cell}} / N_{\text{atoms}}$ ($\text{\AA}^3/\text{atom}$) |
| **3** | `mean Row` | **0.03376** (3.4%) | Magpie Periodic | Stoichiometric mean of periodic table row |
| **4** | `avg_dev NsUnfilled` | **0.03197** (3.2%) | Magpie Orbital | Dispersion of unfilled $s$-shell valence states |
| **5** | `volume` | **0.02632** (2.6%) | CIF Lattice | Unit cell volume in $\text{\AA}^3$ |
| **6** | `mean NpUnfilled` | **0.02620** (2.6%) | Magpie Orbital | Mean of unfilled $p$-shell valence states |
| **7** | `G_per_atom` | **0.02562** (2.6%) | Elasticity | Shear modulus normalized by atom count |
| **8** | `cif_lat_c` | **0.02519** (2.5%) | CIF Lattice | Unit cell $c$-axis vector length ($\text{\AA}$) |
| **9** | `maximum CovalentRadius` | **0.02339** (2.3%) | Magpie Steric | Maximum covalent radius in formula |
| **10** | `K_per_atom` | **0.02334** (2.3%) | Elasticity | Bulk modulus normalized by atom count |

---

### How We Obtain Them & Physical Interpretation

#### 1. `volume_per_atom` ($\text{\AA}^3/\text{atom}$)
* **How it is obtained**: Total unit cell volume divided by the number of atoms in the unit cell:
  $$V_{\text{pa}} = \frac{V_{\text{cell}}}{N}$$
* **Physical Role**: **Lattice Free Volume**. Close-packed crystals have $V_{\text{pa}} \approx 10\text{--}14\text{ \AA}^3/\text{atom}$. Open superionic framework conductors (like NASICON or Garnets) have $V_{\text{pa}} > 20\text{ \AA}^3/\text{atom}$, providing spacious interstitials for unhindered hopping.

#### 2. `mean Row`
* **How it is obtained**:
  $$\overline{\text{Row}} = \sum_i \left(\frac{N_i}{N_{\text{total}}}\right) \cdot \text{Row}_i$$
* **Physical Role**: **Polarizability of the Electron Cloud**. Higher periodic rows (e.g. Row 4 Ge, Row 5 Zr/La) have large, diffuse, highly polarizable electron clouds that screen electrostatic attraction between framework anions and moving $\text{Li}^+$.

#### 3. `avg_dev NsUnfilled` & `mean NpUnfilled`
* **How it is obtained**: From atomic ground-state electronic configurations (e.g., Li is $[\text{He}]2s^1 \implies Ns_{\text{unfilled}} = 1$):
  $$\Delta Ns_{\text{unfilled}} = \sum_i w_i \cdot |Ns_{\text{unfilled}, i} - \overline{Ns}_{\text{unfilled}}|$$
* **Physical Role**: **Chemical Bond Covalency**. Captures the availability of empty $s$ and $p$ valence orbitals to participate in transient covalent bonding during the saddle-point transition.

---

## 3. Model 3 (V6): OBLiEx Domain Adaptation Corrector (145 Descriptors)

### Purpose
To predict the **experimental reality gap** ($\Delta_{\text{exp}} = \log_{10} \sigma_{\text{exp}} - \log_{10} \sigma_{\text{base}}$), correcting for grain boundary resistance, pellet compaction anisotropy, and synthesis defects.

### Top CIF & Structural Features by LightGBM Split Frequency

| Rank | Feature Name | Tree Splits | Family | Physical Role in Experimental Correction |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `c` | **63** | CIF Lattice | **Anisotropic Channel Pinching**: Compaction along the $c$-axis during pellet pressing pinches 1D/2D channels. |
| **2** | `Space group #` | **43** | Crystallography | **Grain Boundary Symmetry**: High-symmetry cubic systems (#230) form low-resistance grain boundaries; monoclinic (#14) form high-impedance boundaries. |
| **3** | `a` | **38** | CIF Lattice | Basal plane transport aperture. |
| **4** | `avg_dev GSvolume_pa`| **34** | Volume Mismatch | **Lattice Strain**: Measures local volume distortions that create trapping defects. |
| **5** | `mean MeltingT` | **32** | Sinterability | High melting points indicate refractory materials that sinter poorly, resulting in porous, high-resistance pellets. |
| **6** | `mean CovalentRadius`| **31** | Anion Void Size | Determines whether channels stay open after high-temperature annealing. |
| **7** | `stoich_0-norm` | **26** | Complexity | Number of unique elements in formula (entropy of mixing). |

---

## 4. Model 1 (V4): CIF-Free Composition-Only PIML (19 Descriptors)

### Purpose
To predict experimental conductivity ($\log_{10} \sigma_{\text{exp}}$) on 971 laboratory-synthesized materials **without requiring any crystal coordinates or `.cif` files**.

### The 19 Handcrafted Features & Ranking

| Rank | Feature Name | Tree Importance | Formulation | Physical Role |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `soft_anion_frac` | **0.184** (18.4%) | $(N_{\text{S}} + N_{\text{Cl}} + N_{\text{Br}} + N_{\text{I}}) / N$ | **Pearson HSAB**: Soft, polarizable anions deform easily to allow fast $\text{Li}^+$ hopping. |
| **2** | `chi_contrast` | **0.142** (14.2%) | $\chi_{\text{anion}} - \chi_{\text{mobile}}$ | **Bond Ionicity**: High difference creates deep electrostatic traps; low difference enables fast sliding. |
| **3** | `anion_chi` | **0.118** (11.8%) | Weighted $\chi$ of non-alkali elements | Average electronegativity of the framework sublattice. |
| **4** | `is_sulfide` | **0.095** (9.5%) | Binary flag ($1$ if S, no O) | Sulfide conductors generally exhibit 2–3 orders of magnitude higher conductivity. |
| **5** | `r_ratio` | **0.082** (8.2%) | $r_{\min} / r_{\max}$ | Ratio of smallest to largest atomic radius (governs interstitial void sizing). |
| **6** | `avg_r` | **0.071** (7.1%) | $\sum (N_i/N) \cdot r_i$ | Average atomic radius (larger framework creates wider channels). |
| **7** | `mobile_ion_frac` | **0.065** (6.5%) | $(N_{\text{Li}} + N_{\text{Na}}) / N$ | Charge carrier density. |
| **8** | `mw` & `avg_aw` | **0.059** (5.9%) | Molecular weight / $N$ | Framework mass dictates vibrational attempt frequency ($\nu_0 \propto \sqrt{k/M}$). |
| **9** | `hard_anion_frac` | **0.051** (5.1%) | $(N_{\text{O}} + N_{\text{F}}) / N$ | Hard, non-polarizable anions that tightly bind cations. |
| **10** | `is_halide` | **0.044** (4.4%) | Binary flag for Cl, Br, I | Halide electrolyte classification. |

---

## 5. Comparative Defense Summary: Why Each Model Uses Different Features

| Question | Model 1 (V4) | Model 2 (V5) | Model 3 (V6) | Model 4 (V8) |
| :--- | :--- | :--- | :--- | :--- |
| **What does it predict?** | Exp. $\log_{10} \sigma$ | DFT $E_a$ and prefactor $A$ | Exp. Residual $\Delta$ | DFT Min Barrier $E_a$ |
| **Does it need CIF?** | **No** (Composition only) | **Yes** (CIF + MP data) | **Yes** (CIF + Lab data) | **Yes** (CIF coordinates) |
| **Number of features** | 19 | 80 (from 343) | 145 | 190 |
| **Dominant Feature** | `soft_anion_frac` (HSAB) | `density` & free volume | `c` axis & Space Group | `li_cn_min` (Bottleneck) |
| **Primary Advantage** | Instant chemical screening | Rigorous physical baseline | Bridges lab reality gap | Microscopic hopping physics |
