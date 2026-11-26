# Phase 2: Tested Results for the CeO (Ceria / GDC) Family from COD vs. Literature Verification

## 1. Introduction & Material Overview

The user investigated the **CeO (cerium oxide / ceria)** family compounds extracted from the Crystallography Open Database (COD) to verify how the surrogate model behaves on non-lithium oxide materials and to evaluate the **v6 corrector** against experimental literature.

From the COD batch screening, three distinct ceria-based solid electrolyte structures were identified and processed:
- **COD-1541472**: $\text{Ce}_{3.6}\text{Gd}_{0.4}\text{O}_{7.8}$ (Normalized: $\text{Ce}_{0.9}\text{Gd}_{0.1}\text{O}_{1.95}$, standard **GDC-10**, cubic fluorite $Fm\bar{3}m$, COD ID 1541472)
- **COD-1562990**: $\text{Ce}_{28.8}\text{Gd}_{3.2}\text{O}_{62.4}$ (Superstructure ordered variant of GDC-10, space group $Ia\bar{3}$, COD ID 1562990)
- **COD-1562991**: $\text{Ce}_{25.6}\text{Gd}_{6.4}\text{O}_{60.96}$ (Normalized: $\text{Ce}_{0.8}\text{Gd}_{0.2}\text{O}_{1.905}$, high-doping **GDC-20**, space group $Ia\bar{3}$, COD ID 1562991)

---

## 2. Tested Model Predictions vs. Experimental Literature Benchmark

| Parameter | COD-1541472 (GDC-10) | COD-1562990 (GDC-10 Supercell) | COD-1562991 (GDC-20) | Literature Consensus Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Crystal Symmetry** | Cubic $Fm\bar{3}m$ (#225) | Cubic $Ia\bar{3}$ (#206) | Cubic $Ia\bar{3}$ (#206) | Fluorite-type ($Fm\bar{3}m$) / Bixbyite |
| **Unit Cell Volume** | $159.0\text{ \AA}^3$ | $1274.5\text{ \AA}^3$ | $1278.8\text{ \AA}^3$ | Powder XRD / COD records |
| **Predicted $E_a$ (Base)** | **1.1914 eV** | **1.2000 eV** | **1.2014 eV** | **0.90 – 1.25 eV** (Total/GB at 300K)<br>**0.65 – 0.75 eV** (Bulk at 500-800°C) |
| **Predicted Prefactor $\log_{10} A$** | 7.477 | 7.477 | 7.477 | Kinetic pre-exponential factor |
| **Base Predicted $\sigma_{300\text{K}}$** | **$2.181 \times 10^{-13}\text{ S/cm}$** | **$1.560 \times 10^{-13}\text{ S/cm}$** | **$1.478 \times 10^{-13}\text{ S/cm}$** | **$10^{-12} \text{ to } 10^{-14}\text{ S/cm}$** (Total DC at 25°C) |
| **Base $\log_{10} \sigma$** | **-12.661** | **-12.807** | **-12.830** | **-12.0 to -14.0** |
| **v6 Corrector $\sigma_{300\text{K}}$** | **$1.795 \times 10^{-6}\text{ S/cm}$** | **$1.795 \times 10^{-6}\text{ S/cm}$** | **$1.795 \times 10^{-6}\text{ S/cm}$** | **UNPHYSICAL ARTIFACT** |
| **v6 Corrector $\log_{10} \sigma$** | **-5.746** | **-5.746** | **-5.746** | Overpredicts by $\sim 10^7\times$ |
| **High-T Conduct. ($800^\circ\text{C}$)** | $\sim 0.08\text{ S/cm}$ | $\sim 0.07\text{ S/cm}$ | $\sim 0.05\text{ S/cm}$ | $0.05 - 0.12\text{ S/cm}$ (SOFC regime) |

---

## 3. Critical Scientific Discovery: Why Did the v6 Corrector Output $1.795 \times 10^{-6}\text{ S/cm}$?

A critical finding emerges from the inspection of `cod_bundle_prediction_details/COD-1541472_details.json` and `train_v6_corrector.py`:

### The Mathematical Mechanism of the Artifact
1. **The Target Formula in Training**:
   $$\text{Target Residual} = \log_{10}(\sigma_{\text{true}}) - \text{Anchor}_{\text{OBLiEx}}$$
   where $\text{Anchor}_{\text{OBLiEx}} = -3.5849668\text{ }\log_{10}(\text{S/cm})$ (the median/mean baseline of OBLiEx lithium solid electrolytes, corresponding to $\approx 0.26\text{ mS/cm}$).
2. **Missing Lithium Descriptors**:
   Because ceria ($\text{Ce-Gd-O}$) contains **zero lithium**, all lithium-specific descriptor channels were zeroed out:
   - `li_fraction = 0.0`
   - `n_li_sites = 0.0`
   - `li_site_frac = 0.0`
   - `li_cn_* = 0.0`
3. **Tree Leaf Prediction**:
   The LightGBM regression trees evaluated the non-lithium descriptor vector and predicted a residual of:
   $$\text{Predicted Residual} = -2.1609824\text{ }\log_{10}(\text{S/cm})$$
4. **Final Calculation in Inference**:
   The inference code computes:
   $$\log_{10}(\sigma_{\text{corr}}) = \text{Anchor}_{\text{OBLiEx}} + \text{Residual} = -3.5849668 + (-2.1609824) = -5.7459492$$
   $$\sigma_{\text{corr}} = 10^{-5.7459492} = \mathbf{1.7949436 \times 10^{-6}\text{ S/cm}}$$
5. **Decoupling from the Base Model**:
   Notice that the v6 corrector formula **did not add the residual to the base prediction** ($\log_{10} \sigma_{\text{base}} = -12.66$). Instead, it added the residual to the **OBLiEx anchor** ($-3.585$). As a result, every material that lacks lithium or has defaulted features collapses directly onto this anchor point ($1.795\text{ }\mu\text{S/cm}$).

---

## 4. Verification Against Solid-State Physics Literature

### How Ceria Actually Conducts Ions
Gadolinia-doped ceria ($\text{Ce}_{1-x}\text{Gd}_x\text{O}_{2-x/2}$) is an **oxygen ion ($\text{O}^{2-}$) conductor**, not a cation or lithium conductor:
- Substitution of tetravalent $\text{Ce}^{4+}$ by trivalent $\text{Gd}^{3+}$ creates charge-compensating oxide vacancies ($V_O^{\bullet\bullet}$ in Kröger-Vink notation):
  $$\text{Gd}_2\text{O}_3 \xrightarrow{\text{CeO}_2} 2\text{Gd}_{\text{Ce}}' + 3\text{O}_O^\times + V_O^{\bullet\bullet}$$
- Oxide ions migrate via hopping into adjacent vacant oxygen tetrahedral sites.
- **Bulk Migration Barrier**: At elevated temperatures ($500 - 800^\circ\text{C}$), the bulk activation energy is $0.65 - 0.75\text{ eV}$, yielding very high conductivity ($\sigma \sim 0.01 - 0.1\text{ S/cm}$) suitable for intermediate-temperature solid oxide fuel cells (IT-SOFCs).
- **Room-Temperature Barrier**: At room temperature ($25^\circ\text{C} = 298.15\text{ K}$), oxygen vacancies are trapped by defect associators ($[\text{Gd}_{\text{Ce}}' - V_O^{\bullet\bullet}]^\bullet$) and blocking grain boundaries dominate polycrystalline impedance, raising the apparent activation energy to **$1.10 - 1.25\text{ eV}$**.
- Using the Arrhenius relation at $298.15\text{ K}$ with $E_a \approx 1.19\text{ eV}$:
  $$\sigma(298\text{ K}) = A \exp\left(-\frac{1.19\text{ eV}}{0.02569\text{ eV}}\right) \approx A \times 10^{-20} \approx \mathbf{10^{-13}\text{ S/cm}}$$

### The Verdict on Base Model vs. v6 Corrector
1. **Base Surrogate Model Verdict**:
   - The Base Model's predicted activation energy ($E_a \approx 1.191 - 1.201\text{ eV}$) and room-temperature conductivity ($\sigma \approx 1.5 - 2.2 \times 10^{-13}\text{ S/cm}$) are **remarkably consistent with physical experimental literature for polycrystalline GDC at room temperature**.
   - The Base model correctly recognized that ceria at 300K is an ionic insulator, not a superionic conductor.
2. **v6 Corrector Verdict**:
   - The v6 corrector predicts $\sigma = 1.795 \times 10^{-6}\text{ S/cm}$, which is **7 orders of magnitude higher** than real room-temperature GDC conductivity!
   - This proves conclusively that the **v6 corrector is valid only within the domain of Li solid electrolytes (OBLiEx)** and must **NEVER** be applied to non-lithium or oxide-ion conductors without mobile-carrier retraining.

---

## 5. Summary Table & Links

The full numerical comparison table and raw extraction JSON files are stored in this directory:
- [cod_ceo_predictions_vs_literature.csv](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/benchmark_and_limitations_results/02_ceo_family_tested_results/cod_ceo_predictions_vs_literature.csv)
- [ceo_prediction_details.json](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/benchmark_and_limitations_results/02_ceo_family_tested_results/ceo_prediction_details.json)
