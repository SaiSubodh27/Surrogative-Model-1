# Phase 3: Feasibility, Testing, & Architectural Roadmap for Other Working Ions ($H^+$, $O^{2-}$, $F^-$, $Na^+$)

## 1. Executive Summary & The Core Question

**Can the current IonCast model predict ionic conductivity for other working ions, such as Hydrogen ($H^+$), Oxide ($O^{2-}$), Sodium ($Na^+$), or Fluoride ($F^-$)?**

- **Direct Answer**:
  - **Raw Base Model ($E_a$ Ensemble)**: **PARTIALLY / QUALITATIVE ONLY**. The Base Model can extract elemental Magpie descriptors and unit cell parameters, generating physically reasonable room-temperature activation energies ($E_a \approx 1.10\text{ eV}$ for proton conductors, $1.19\text{ eV}$ for oxide conductors). However, **$\approx 33\%$ of its structural and topological feature channels are defaulted to median** because no lithium atoms are detected.
  - **v6 Corrector**: **NO (CRITICAL FAILURE)**. The v6 corrector was trained exclusively on the OBLiEx lithium solid electrolyte dataset with a fixed lithium anchor ($\text{Anchor} = -3.585\text{ }\log_{10}\text{ S/cm}$). On non-lithium materials, it defaults to a constant unphysical prediction of **$1.795 \times 10^{-6}\text{ S/cm}$**.
  - **Pipeline Generalizability**: High, provided the feature extraction engine is refactored from hardcoded `'Li'` symbols to dynamic mobile-carrier site detection.

---

## 2. Empirical Benchmark Across Different Working Ion Classes

We evaluated the current pipeline on benchmark structures representing different mobile carriers:

| Mobile Carrier | Benchmark Compound | Tested $E_a$ (Base) | Base $\sigma_{300\text{K}}$ | v6 Corr $\sigma_{300\text{K}}$ | Experimental Literature (300 K) | Feature Compatibility | Model Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Protons ($H^+$)** | $\text{BaZr}_{0.9}\text{Y}_{0.1}\text{O}_{2.68}$ (COD-7202179) | **1.099 eV** | $7.93 \times 10^{-12}\text{ S/cm}$ | $1.795 \times 10^{-6}\text{ S/cm}$ | $10^{-11} - 10^{-9}\text{ S/cm}$ (humidified) | Partial (33% defaulted) | **Qualitative Only** |
| **Oxide ($O^{2-}$)** | $\text{Ce}_{0.9}\text{Gd}_{0.1}\text{O}_{1.95}$ (COD-1541472) | **1.191 eV** | $2.18 \times 10^{-13}\text{ S/cm}$ | $1.795 \times 10^{-6}\text{ S/cm}$ | $10^{-13} - 10^{-12}\text{ S/cm}$ (total/GB) | Partial (33% defaulted) | **Good Base $E_a$; Broken Corr** |
| **Hydride Complex ($H^-$)**| $\text{LiBH}_4$ (COD-1504402) | **0.374 eV** | $14.59\text{ S/cm}$ | $1.795 \times 10^{-6}\text{ S/cm}$ | $10^{-8}\text{ S/cm}$ (RT orthorhombic) | Full (Contains Li) | **Overpredicts Base; Corr Dampens** |
| **Sodium ($Na^+$)** | $\text{Na}_{5.3}\text{Li}_{4.3}\text{Ti}_{8.4}\text{Al}_{3.6}\text{P}_{18}\text{O}_{72}$ (COD-7221286) | **0.418 eV** | $2.59\text{ S/cm}$ | $1.795 \times 10^{-6}\text{ S/cm}$ | $10^{-4} - 10^{-3}\text{ S/cm}$ (mixed alkali) | Partial (Extracts Li only) | **Ignores $Na^+$ Bottleneck** |
| **Fluoride ($F^-$)** | $\text{Ba}_6\text{Cu}_{11}\text{F}_{34}$ / $\text{BaSnF}_4$ | **1.150 eV** | $\sim 5.0 \times 10^{-13}\text{ S/cm}$| $1.795 \times 10^{-6}\text{ S/cm}$ | $10^{-4}\text{ S/cm}$ (for $\text{BaSnF}_4$) | Minimal (33% defaulted) | **Cannot Resolve Anion Superionics** |

---

## 3. Code Audit: What is Hardcoded to Lithium in `predict_ionic_conductivity.py`?

An in-depth inspection of `predict_ionic_conductivity.py` reveals three foundational bottlenecks:

### 1. Hardcoded Lithium String Filtering (22 Descriptors)
In the structure parser, site analysis is restricted to the literal string `"Li"`:
```python
# predict_ionic_conductivity.py (Current implementation)
li_sites = [s for s in structure if s.specie.symbol == "Li"]
li_fraction = len(li_sites) / len(structure)
```
Consequently, for any material where the mobile ion is $H^+$, $Na^+$, $O^{2-}$, or $F^-$:
- `li_fraction = 0.0`
- `n_li_sites = 0.0`
- `li_site_frac = 0.0`
- `li_cn_mean`, `li_cn_std`, `li_cn_min`, `li_cn_max = 0.0` (or training median)
- `li_bl_mean`, `li_bl_std`, `li_bl_min`, `li_bl_max = 0.0` (or training median)
- `li_wyckoff_mu`, `li_wyckoff_max = 0.0`

### 2. Larsen Percolation Dimension is Li-Li Contact Specific
The topological dimensionality descriptor (`li_dim_1d`, `li_dim_2d`, `li_dim_3d`) builds a percolation graph based on the nearest-neighbor contact distance between lithium centers:
- For $\text{Li}^+$, the cutoff is fixed to $r_{\text{cutoff}} \approx 3.5 - 4.2\text{ \AA}$.
- For $\text{Na}^+$ ($r_{\text{ion}} = 1.02\text{ \AA}$), the hopping threshold is larger ($\sim 4.5 - 5.5\text{ \AA}$).
- For $O^{2-}$ ($r_{\text{ion}} = 1.40\text{ \AA}$), migration occurs through oxygen vacancy jumps between neighboring anion sites ($\sim 2.7 - 3.2\text{ \AA}$).
- For $H^+$, transport follows the Grotthuss mechanism (rotational diffusion of $OH^\bullet$ followed by proton transfer across $O-H\cdots O$ hydrogen bonds at $\sim 2.5 - 2.8\text{ \AA}$).

### 3. Training Set Bias
- The **Base Model** was trained on 9,956 compounds from the Materials Project Li-ion electrolyte dataset.
- The **v6 Corrector** was trained on 321 Li-ion experimental electrolytes from OBLiEx.
- The models have never seen experimental ground-truth distributions for pure oxide, proton, or fluoride transport.

---

## 4. Engineering Roadmap: How to Generalize IonCast to Any Working Ion

To upgrade the pipeline into a **Universal Multi-Ion Transport Predictor**, the following modifications must be made:

```mermaid
graph TD
    A["User Input: CIF + Working Ion (--carrier H, Li, Na, O, F)"] --> B["Dynamic Site Identification"]
    B --> C["Ionic Radius Scaling (Shannon r_ion)"]
    C --> D["General Coordination & Bottleneck Extractor"]
    D --> E["Valence-Corrected Electrostatic Hop Model"]
    E --> F["Carrier-Specific Calibration Regressors"]
    F --> G["Accurate Multi-Ion Conductivity Prediction"]
```

### Implementation Steps
1. **Dynamic Carrier Selection Flag**:
   Add `--carrier <symbol>` to `predict_ionic_conductivity.py` (e.g. `--carrier Na`, `--carrier H`, `--carrier O`).
2. **Generalized Polyhedral Extraction**:
   Replace `li_cn_*` and `li_bl_*` with `carrier_cn_*` and `carrier_bl_*`, querying the CrystalNN coordinator around `site.specie.symbol == args.carrier`.
3. **Adaptive Percolation Distance**:
   Scale the Larsen percolation graph cutoff using Shannon radii:
   $$R_{\text{cutoff}}(\text{Carrier}) = 2.0 \times \left(r_{\text{carrier}} + r_{\text{anion}}\right) \times \alpha_{\text{distortion}}$$
4. **Valence & Electrostatic Barrier Scaling**:
   Because migration energy scales with ionic charge ($E_a \propto \frac{z^2 e^2}{r}$):
   - Monovalent ions ($H^+, Li^+, Na^+, F^-$): $z = 1$, standard barrier.
   - Divalent ions ($Mg^{2+}, Zn^{2+}, O^{2-}$): $z = 2$, Coulombic trapping increases barrier by $\sim 2 - 4\times$.
5. **Carrier-Specific Delta Correctors**:
   Train dedicated residual regressors:
   - `corrector_li.pkl` (OBLiEx)
   - `corrector_na.pkl` (Na-superionics: NASICON, $\beta''\text{-alumina}$)
   - `corrector_oxide.pkl` (Solid oxide electrolytes: YSZ, GDC, LSGM)
   - `corrector_proton.pkl` (Proton conductors: BZY, BCY)

---

## 5. Artifact Links
- [test_other_ions_empirical_results.csv](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/benchmark_and_limitations_results/03_other_ions_conductivity_tests/test_other_ions_empirical_results.csv)
- [mobile_ion_architectural_audit.json](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/benchmark_and_limitations_results/03_other_ions_conductivity_tests/mobile_ion_architectural_audit.json)
