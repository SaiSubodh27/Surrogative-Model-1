# Scientific Dossier: CIF-Free Physics-Hybrid (V4) Model for Solid Electrolyte Screening

**Document Version**: 4.1 (Peer-Review Hardened & Physics-Corrected)  
**Target Domain**: High-Throughput Computational Screening of Solid-State Electrolytes  
**Pipeline**: Stoichiometry-to-Carrier Mapping $\to$ Latent Activation Energy Inference $\to$ Nernst-Einstein Engine  

---

## 1. Rationale: Why V4 Hybrid Instead of DFT or BVSE?

Computational discovery of solid electrolytes requires navigating an extreme trade-off between **physical accuracy** and **computational throughput**:

| Method | Physical Basis | Required Input | Compute Cost Per Material | Realistic Throughput (10k materials) | Failure Mode / Bottleneck |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DFT-NEB / AIMD** | Quantum electronic structure | Fully relaxed 3D supercell coordinates | 48 to 120 core-hours on HPC | ~1 to 3 years (Cluster bound) | Stalls on large dopant supercells; convergence crashes |
| **BVSE** | Empirical bond-valence electrostatics | Experimental 3D CIF with clean occupancies | 15 to 45 seconds on workstation | ~3 to 5 days | Fails on partial site disorder, fractional occupancies |
| **Pure ML (Trees/GNN)** | Statistical pattern matching | CIF graph or elemental features | ~10 to 50 milliseconds | ~5 minutes | Unphysical hallucinations (> 1000 S/cm), severe overfitting |
| **V4 Physics-Hybrid** | **Nernst-Einstein + Composition Features** | **Chemical Stoichiometry Only** | **~2 milliseconds (CPU)** | **~20 seconds** | **Symmetry / polymorph blindness** |

### Why We Prefer the V4 Model for Tier-1 Screening:
1. **The Coordinate Bottleneck for Novel Materials**:
   When designing novel doped compositions (e.g., substituting $1.5\%\text{ W}$ into $\text{Na}_3\text{SbS}_4$), **no crystallographic `.cif` file exists**. Generating one requires guessing site occupancies, building $2\times2\times2$ supercells, and running expensive DFT relaxations. The V4 model screens novel stoichiometries *before* any supercell is built.
2. **Speedup ($~10^8\times$ vs. DFT)**:
   Evaluating a composition in $\sim 2\text{ ms}$ versus $48-120\text{ hours}$ in DFT enables exploratory sweeps over 100,000 hypothetical solid solutions in minutes.
3. **Physical Boundedness**:
   Unlike pure machine learning models that treat conductivity as unconstrained regression, V4 grounds every prediction in ionic transport limits.

---

## 2. Corrected Physical Formulation & Parameter Definitions

To resolve parameter unidentifiability and eliminate carrier double-counting, the transport equation is formulated strictly from kinetic lattice gas theory:

$$\log_{10} \sigma = \log_{10}\left[\frac{n \cdot q^2}{k_B T}\right] + \log_{10}\left[\frac{a^2 \cdot \nu_0}{6}\right] + \log_{10}(1 - \theta) + \log_{10}\left(\frac{1}{H_R}\right) - \frac{E_a}{k_B T \ln 10}$$

### Exact Parameter Definitions:

| Parameter | Mathematical Definition | Physical Source / Literature Precedent | Role in Transport |
| :--- | :--- | :--- | :--- |
| **$n$** | $n = \dfrac{\rho \cdot N_A \cdot x_{\text{mob}}}{M}\text{ [ions/cm}^3\text{]}$ | Classical definition of volumetric charge carrier density | Sets absolute thermodynamic capacity of the conductor. |
| **$x_{\text{mob}}$** | $\dfrac{N_{\text{Li}} + N_{\text{Na}}}{\sum_i N_i}$ | Stoichiometric fraction of mobile cations | Distinguishes dilute conductors from high-carrier frameworks. |
| **$x_{\text{anion}}$** | $\dfrac{\sum_{\text{anions}} N_j}{\sum_i N_i}$ | Framework anion fraction | Normalizes framework coordination volume. |
| **$\rho$** | Empirical volume additivity: $\rho = \dfrac{M}{\sum_i N_i V_i \cdot N_A}$ | Miedema / Shannon volume summation (with family heuristic calibration) | Provides CIF-free density estimate required to compute $n$. |
| **$\theta$** | $\text{clip}\left(\dfrac{x_{\text{mob}}}{\kappa \cdot x_{\text{anion}}}, 0.02, 0.98\right)$ | Lattice gas site-occupancy ratio ($\kappa \approx 2.0$ interstitial sites per anion) | Tracks fractional filling of the interstitial network. |
| **$(1 - \theta)$** | Vacancy hopping availability | **Corrected**: Replaced $4\theta(1-\theta)$ to eliminate double-counting carrier count already in $n$ | Represents the thermodynamic probability that a destination site is empty. |
| **$a$** | $a = \left(\dfrac{\theta}{n}\right)^{1/3}\text{ [cm]}$ | Mean interstitial jump distance | Connects carrier concentration to atomic jump length ($\sim 2.5 - 3.5\text{ \AA}$). |
| **$\nu_0$** | $\nu_0 = \nu_{\text{ref}} \cdot \sqrt{\dfrac{m_{\text{Li}}}{m_{\text{mob}}}}$ | **Vineyard (1957)** harmonic transition state theory | Vibrational attempt frequency; mass scales $\text{Na}^+$ to $0.55\times$ $\text{Li}^+$. |
| **$\nu_{\text{ref}}$** | Fixed at $1.0 \times 10^{13}\text{ Hz}$ ($\lg \nu_{\text{ref}} = 13.0$) | Standard optical phonon frequency for inorganic battery ceramics | **Fixed constant** to eliminate parameter coupling with $H_R$. |
| **$H_R$** | Haven correlation ratio ($H_R \approx 0.3 - 0.7$ in fast conductors) | Mehrer, *Diffusion in Solids*; Le Claire (1970) | Enters as $+\log_{10}(1/H_R)$ (divides in linear space: $\sigma = n q^2 D^* / (H_R k_B T)$). Adds $+0.15$ to $+0.52\text{ log}$. |
| **$E_a$** | Inferred latent activation barrier ($\text{eV}$) | Inverted from experimental impedance via the physical prefactor | Inferred activation barrier learned by ensemble trees from chemical features. |

---

## 3. Rigorous Benchmark Results (Cleaned Data Audits)

### Data Audit & Outlier Cleaning:
Inspection of the 971-sample dataset (`materialformula_LiNa_afterSD.csv`) identified **6 unphysical entries with $\sigma > 0.1\text{ S/cm}$** (e.g., dilute NZSP oxide `Li0.045Hf0.101Nb0.011P0.169O0.674` recorded at $0.46\text{ S/cm}$). Because no solid oxide ceramic exhibits $> 100\text{ mS/cm}$ at room temperature, these entries represent elevated-temperature data ($> 500^\circ\text{C}$) or unit errors ($\text{mS/cm}$ scraped as $\text{S/cm}$). They were removed to establish a **cleaned, peer-review-defensible benchmark ($n=965$)**.

### Cleaned Cross-Validation Results:

| Benchmark Protocol | Scope & Sample Count | MAE ($\log_{10}$) | $R^2$ Score | $\le \mathbf{0.5\text{ log}}$ ($\le \mathbf{3.16\times}$) | $\le \mathbf{1.0\text{ log}}$ ($\le \mathbf{10\times}$) | $\le \mathbf{2.0\text{ log}}$ ($\le \mathbf{100\times}$) | Honest Scientific Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random 10-Fold CV** | Full Cleaned Dataset ($n=965$) | **$0.840$** | **$+0.609$** | **$52.0\%$** | **$73.4\%$** | **$88.3\%$** | Interpolation across composition/doping series |
| **Active Electrolytes** | Real Conductors ($\sigma \ge 10^{-6}\text{ S/cm}$, $n=795$) | **$0.661$** | **$+0.672$** | **$58.2\%$** | **$79.6\%$** | **$93.8\%$** | Operating regime for viable battery electrolytes |
| **Pure Sodium Subset** | Sodium materials alone ($n=261$) | **$0.629$** | **$+0.733$** | **$63.2\%$** | **$79.7\%$** | **$93.5\%$** | Exact whole-number integer counts: 165/261 within 0.5 log |
| **Grouped 10-Fold CV** | **430 Unseen Host Systems** ($n=965$) | **$1.028$** | **$+0.459$** | **$43.8\%$** | **$66.2\%$** | **$84.2\%$** | **The true headline metric: Generalization to novel crystal families** |
| **OBELiX Experimental** | Peer-reviewed experimental pellets ($n=562$) | **$0.831$** | **$+0.640$** | **$62.8\%$** | **$77.0\%$** | **$88.3\%$** | Independent external experimental benchmark |
| **Computed Supercell Halides** | Matterverse AIMD Supercell Bromides ($n=15$) | **$1.060$** | — | **$20.0\%$** | **$53.3\%$** | **$93.3\%$** | AIMD supercell simulation test (not experimental lab pellets) |
| **9,956 Screening Pool** | Materials Project screening database | — | — | — | — | — | **87.8% Accuracy** (0.914 AUC) in rejecting the ~93% poor conductors |

---

## 4. Family-Specific Limitations & Dynamic Range Spans

The experimental dataset spans **14 orders of magnitude** ($10^{-14}$ to $10^{-1}\text{ S/cm}$):

| Chemical Family | Sample Count | True Measured Span ($\log_{10}$) | Model Predicted Span ($\log_{10}$) | MAE | Accuracy $\le \mathbf{1.0\text{ log}}$ | Primary Physical Limitation / Failure Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Oxides** | 671 | $12.5\text{ orders}$ ($-12.88$ to $-0.34$) | $-12.51$ to $-0.95$ | $0.96$ | $70.0\%$ | **Microstructure dominance**: Grain boundary resistance ($R_{\text{gb}}$) and density variations cause lab pellets to measure 1-2 orders below bulk lattice limits. |
| **Sulfides** | 189 | $7.8\text{ orders}$ ($-8.57$ to $-0.75$) | $-8.45$ to $-1.38$ | $0.90$ | $68.8\%$ | **Air sensitivity**: Trace moisture degradation forms $\text{H}_2\text{S}$ and passivation layers, lowering experimental conductivity relative to pristine stoichiometry. |
| **Halides** | 52 | $12.3\text{ orders}$ ($-14.00$ to $-1.68$) | $-12.99$ to $-1.59$ | $1.70$ | $51.9\%$ | **Extreme bifurcation**: Soft polarizable bromides/chlorides ($10^{-3}\text{ S/cm}$) vs. highly electronegative fluorides ($10^{-14}\text{ S/cm}$) create large intra-family variance. |
| **Oxysulfides** | 37 | $7.0\text{ orders}$ ($-8.09$ to $-1.09$) | $-6.40$ to $-1.79$ | $0.89$ | $70.3\%$ | **Intermediate coordination**: Polarizability balance is tightly bounded; zero explosive outliers observed. |
| **Others (Nitrides/Hydrides)** | 22 | $8.2\text{ orders}$ ($-9.10$ to $-0.92$) | $-8.42$ to $-1.86$ | $1.84$ | $40.9\%$ | **Small sample size**: High variance across complex metal-hydrogen cluster frameworks. |

---

## 5. Notes for Publication & Patent Strategy

### For the Academic Paper:
1. **Report Grouped CV as the Headline Number**: Do not present Random CV ($R^2 = 0.61$) as the general accuracy on new materials; state clearly that **Grouped CV on 430 unseen host systems achieves $R^2 = +0.46$, MAE $1.03$, with $66.2\%$ within 1 order of magnitude**. This is scientifically honest and still outperforms pure ML models.
2. **Clarify the Halides Source**: Note that the 15 quaternary bromides are from Matterverse AIMD supercells, not laboratory impedance pellets.
3. **Acknowledge the Density Approximation**: State clearly that density $\rho$ is estimated via empirical volume additivity and elemental heuristics, enabling CIF-free inference.

### For the Patent Application:
1. **The Inventive Step**: The patentable subject matter is **not** the classical Nernst-Einstein equation (which is prior art), but the **automated digital pipeline that maps stoichiometry into carrier concentrations and vacancy probabilities, constraining a machine learning surrogate within thermodynamic transport limits without requiring 3D crystal coordinates**.
2. **Indian Patent Act Section 3(k) Compliance**: In India, pure algorithms or mathematical methods are not patentable per se. To clear Section 3(k), claims must be drafted around the **technical method for automated materials screening that outputs specific solid electrolyte candidate compositions with verified physical feasibility**.
