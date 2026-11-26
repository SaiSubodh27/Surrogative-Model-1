# Phase 4: Solid Electrolyte Families Coverage Matrix & Rare Earth Material Limitations

## 1. Executive Summary

This report delivers a rigorous evaluation of:
1. The **complete landscape of solid electrolyte material families** (which families are covered, underrepresented, or missing).
2. An **empirical benchmark of model accuracy** for **Rare Earth (RE)** versus **Non-Rare Earth** materials in both the Base Model and v6 Corrector.
3. The fundamental **physical, chemical, and computational limitations** associated with rare earth elements in solid electrolyte discovery.

---

## 2. Empirical Accuracy Benchmark: Rare Earth vs. Non-Rare Earth Materials

Rare Earth elements ($\text{Sc, Y, La, Ce, Pr, Nd, Pm, Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Yb, Lu}$) are represented in **94 out of 292 valid experimental materials (32.19%)** in OBLiEx.

### Performance Breakdown Table
| Category | Material Count | Base MAE ($\log_{10}$) | Corr MAE ($\log_{10}$) | Base RMSE | Corr RMSE | Base Median | Corr Median | Base $R^2$ | Corr $R^2$ | MAE Improvement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rare-Earth Containing (RE)** | **94** (32.2%) | **1.8463** | **0.3609** | 2.6621 | **0.5067** | 1.2851 | **0.2330** | -0.5921 | **+0.9422** | **1.4854 orders (80.5%)** |
| **Non-Rare-Earth (Non-RE)** | **198** (67.8%) | **2.9974** | **0.5430** | 3.9032 | **0.7719** | 1.9788 | **0.3208** | -0.6208 | **+0.9370** | **2.4544 orders (81.9%)** |
| **Overall Dataset** | **292** (100%) | **2.6267** | **0.4843** | 3.5532 | **0.7001** | 1.7788 | **0.2938** | -0.5880 | **+0.9387** | **2.1424 orders (81.6%)** |

### Key Empirical Findings:
1. **Lower Error on Rare Earth Compounds**: Counterintuitively, the v6 Corrector achieves **lower MAE on Rare Earth compounds (0.3609 orders) than on non-RE compounds (0.5430 orders)**.
2. **Why RE Accuracy is High**:
   - The RE subset is overwhelmingly dominated by two well-behaved, structurally uniform families:
     - **Garnets ($\text{Li}_7\text{La}_3\text{Zr}_2\text{O}_{12}$)**: 52 compounds ($\text{Corr MAE} = 0.2173$)
     - **Perovskites ($\text{Li}_{3x}\text{La}_{2/3-x}\text{TiO}_3$, LLTO)**: 25 compounds ($\text{Corr MAE} = 0.3799$)
   - These materials possess rigid, high-symmetry cubic frameworks where lanthanum acts as a heavy, immobile spectator cation.
3. **Distribution of Rare Earth Families in OBLiEx**:
   - Garnet ($\text{La}$): 52
   - Perovskites ($\text{La}$): 25
   - Halides ($\text{Y, Er, Sc}$): 3
   - Lanthanumlithiumoxide ($\text{La}$): 3
   - Oxides ($\text{La, Ce}$): 3
   - Molybdates ($\text{La, Nd}$): 3
   - Phosphates, Nitridosilicates, NASICON, Silicates, Argyrodites: 1 each

---

## 3. Comprehensive Solid Electrolyte Families Coverage Matrix

| Family Group | Representative Formulas | Carrier | OBELiX Count | Status | Key Strengths & Bottlenecks |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Garnets** | $\text{Li}_7\text{La}_3\text{Zr}_2\text{O}_{12}$ (LLZO:Ta,Nb,Al) | $\text{Li}^+$ | 52 | **WELL COVERED** | High bulk $\sigma$ ($1\text{ mS/cm}$), wide voltage window; air-sensitive $\text{Li}_2\text{CO}_3$ surface layer |
| **Argyrodites** | $\text{Li}_6\text{PS}_5\text{Cl}, \text{Li}_6\text{PS}_5\text{Br}, \text{Li}_6\text{PS}_5\text{I}$ | $\text{Li}^+$ | 44 | **WELL COVERED** | Excellent ductility, $1-10\text{ mS/cm}$; narrow electrochemical stability window |
| **NASICONs** | $\text{Li}_{1.5}\text{Al}_{0.5}\text{Ti}_{1.5}(\text{PO}_4)_3$ (LATP, LAGP) | $\text{Li}^+, \text{Na}^+$ | 34 | **WELL COVERED** | High moisture stability, $3\text{D}$ channels; $\text{Ti}^{4+}$ reduction against Li metal |
| **Perovskites** | $\text{Li}_{0.33}\text{La}_{0.56}\text{TiO}_3$ (LLTO) | $\text{Li}^+$ | 27 | **WELL COVERED** | High bulk conductivity ($1\text{ mS/cm}$); severe grain boundary resistance ($10^{-5}\text{ S/cm}$) |
| **LGPS & Thio-LISICON** | $\text{Li}_{10}\text{GeP}_2\text{S}_{12}, \text{Li}_3\text{PS}_4, \text{Li}_7\text{P}_3\text{S}_{11}$ | $\text{Li}^+$ | 21 | **WELL COVERED** | Record conductivity ($12-25\text{ mS/cm}$); extreme moisture sensitivity ($\text{H}_2\text{S}$ gas) |
| **Halides** | $\text{Li}_3\text{YCl}_6, \text{Li}_3\text{InCl}_6, \text{Li}_3\text{ScCl}_6, \text{Li}_3\text{ErCl}_6$ | $\text{Li}^+$ | 11 | **UNDERREPRESENTED** | High oxidative stability ($>4.2\text{ V}$); moisture sensitive; limited synthesis data |
| **Anti-perovskites** | $\text{Li}_3\text{OCl}, \text{Li}_3\text{OBr}$ | $\text{Li}^+$ | 3 | **UNDERREPRESENTED** | Low melting point, high compliance; hygroscopic, difficult phase purity |
| **Complex Hydrides** | $\text{LiBH}_4, \text{Li}_2(\text{BH}_4)(\text{NH}_2)$ | $\text{Li}^+, \text{H}^-$ | 3 | **UNDERREPRESENTED** | Lightweight, high compliance; phase transition dependent ($>115^\circ\text{C}$) |
| **Fluorite Oxides** | $\text{Ce}_{1-x}\text{Gd}_x\text{O}_{2-\delta}\text{ (GDC)}, \text{YSZ}$ | $\text{O}^{2-}$ | **0** | **CRITICAL GAP** | High-T SOFC standard ($0.1\text{ S/cm}$ at $800^\circ\text{C}$); room-temperature insulator ($10^{-13}\text{ S/cm}$) |
| **Protonic Perovskites**| $\text{BaZr}_{1-x}\text{Y}_x\text{O}_{3-\delta}\text{ (BZY)}, \text{BCY}$ | $\text{H}^+$ | **0** | **CRITICAL GAP** | Protonic ceramic fuel cells; refractory sintering; hydration dependent |
| **$\beta''$-Alumina / Na-NASICON** | $\text{Na}_{1+x}\text{Zr}_2\text{Si}_x\text{P}_{3-x}\text{O}_{12}, \text{NaAl}_{11}\text{O}_{17}$ | $\text{Na}^+$ | **0** | **CRITICAL GAP** | Sodium-sulfur & Na-ion batteries ($1\text{ mS/cm}$); absent from Li-trained models |

---

## 4. Fundamental Physical & Computational Limitations of Rare Earth Materials

While Lanthanum ($\text{La}^{3+}$) in Garnets and LLTO performs well empirically, deploying machine learning models across broader **Rare Earth (RE) solid electrolytes** encounters five major physical and computational bottlenecks:

### Limitation 1: Localized $4f$ Electrons & DFT Correlation Gaps
- **Strong Electron Correlation**: Lanthanides possess partially filled $4f$ orbitals that are spatially localized within inner core shells. Standard DFT approximations (GGA-PBE) suffer from self-interaction errors.
- **DFT Hubbard $U$ Inconsistency**: The training data from Materials Project uses varying Hubbard $U$ parameters ($\text{GGA}+U$) for certain lanthanides ($\text{Ce}$, $U=5.3\text{ eV}$; $\text{Eu}$, $U=5.0\text{ eV}$), but standard GGA for others. This induces artificial discrepancies in calculated bandgaps, formation energies, and density of states that bias surrogate prefactor and stability features.

### Limitation 2: Redox Instability & Mixed Electronic-Ionic Conduction
- **Multivalent Redox Couples**: In contrast to closed-shell $\text{La}^{3+}$ ($[\text{Xe}] 4f^0$) and $\text{Y}^{3+}$ ($[\text{Kr}] 4d^0$), elements such as:
  $$\text{Ce}^{4+} \leftrightarrow \text{Ce}^{3+}, \quad \text{Eu}^{3+} \leftrightarrow \text{Eu}^{2+}, \quad \text{Sm}^{3+} \leftrightarrow \text{Sm}^{2+}, \quad \text{Pr}^{4+} \leftrightarrow \text{Pr}^{3+}$$
  undergo rapid reduction under low oxygen partial pressure or when exposed to strongly reducing metallic lithium anodes ($\mu_{\text{Li}} = 0\text{ V}$).
- **Failure Mode in Energy Devices**: Reduction induces severe **$n$-type electronic conduction**, transforming the solid electrolyte into a mixed ionic-electronic conductor (MIEC) that causes self-discharge and battery dendrite shorting.
- **Current Model Blindness**: The current surrogate model only predicts total ionic conductivity and activation energy—it **cannot predict the electronic transference number ($t_e$) or the critical chemical reduction potential**.

### Limitation 3: High Coordination Scaffolding Role
- Rare earth cations have exceptionally large ionic radii ($r_{\text{La}^{3+}} = 1.16\text{ \AA}$ for $\text{CN}=8$, $1.36\text{ \AA}$ for $\text{CN}=12$).
- In solid electrolytes, they **never act as the mobile charge carrier**. Instead, they act as massive structural pillars (e.g. $\text{LaO}_8$ dodecahedra in garnets, $\text{LaO}_{12}$ cuboctahedra in perovskites, $\text{YCl}_6$ octahedra in halides).
- **Phonon Softening / Inertia**: Heavy lanthanide masses ($\text{La} = 138.9\text{ Da}$, $\text{Lu} = 175.0\text{ Da}$) suppress high-frequency optical phonon modes. Standard descriptors that rely solely on mean atomic mass do not decouple framework vibration from carrier jump attempts.

### Limitation 4: Extreme Lanthanide Data Sparsity Outside Lanthanum
- In the OBLiEx dataset:
  - $\text{La}$-containing compounds: **83**
  - $\text{Y}$-containing compounds: **5**
  - $\text{Ce}$-containing compounds: **3**
  - $\text{Nd}$-containing compounds: **2**
  - $\text{Er, Sc, Gd}$-containing compounds: **1 each**
  - $\text{Pr, Sm, Eu, Tb, Dy, Ho, Tm, Yb, Lu}$: **0 in OBLiEx!**
- **Implication**: Any model claiming generalized accuracy across "rare earth solid electrolytes" is in reality **memorizing Lanthanum garnets and titanates**. Predictions on $\text{Pr, Sm, Tb}$, or $\text{Yb}$ substituted halides or garnets suffer from high epistemic uncertainty.

### Limitation 5: Temperature-Dependent Polymorphism & Order-Disorder Transitions
- Rare-earth halides (e.g. $\text{Li}_3\text{YCl}_6, \text{Li}_3\text{ErCl}_6$) undergo temperature-sensitive transformations between monoclinic $C2/m$ and trigonal $P\bar{3}m1$ phases, with conductivity jumping by over an order of magnitude due to dynamic site disorder. Static ground-state CIF descriptors cannot capture this configurational entropy.

---

## 5. Artifact Links
- [rare_earth_vs_non_re_metrics.csv](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/benchmark_and_limitations_results/04_rare_earth_and_family_coverage/rare_earth_vs_non_re_metrics.csv)
- [solid_electrolyte_families_coverage_matrix.csv](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/benchmark_and_limitations_results/04_rare_earth_and_family_coverage/solid_electrolyte_families_coverage_matrix.csv)
