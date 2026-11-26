# Master Benchmark, Validation, & Limitations Repository

This folder aggregates comprehensive empirical benchmarks, literature verifications, architectural audits, and physical limitation studies across solid-state electrolytes and ionic conductor families.

---

## Directory Navigation & Structure

```
benchmark_and_limitations_results/
├── README.md                                          <-- Master Overview & Navigation
│
├── 01_obliex_v6_family_accuracy/                     <-- Objective 1: Family-by-Family Accuracy
│   ├── obliex_family_accuracy_metrics.csv             <-- Complete numerical table (all 40 OBLiEx families)
│   ├── obliex_major_families_benchmark.csv            <-- Filtered benchmark table (major families N >= 5)
│   └── obliex_family_accuracy_report.md               <-- Detailed technical report & analysis
│
├── 02_ceo_family_tested_results/                      <-- Objective 2: CeO (Ceria / GDC) COD Verification
│   ├── cod_ceo_predictions_vs_literature.csv          <-- Table comparing COD CeO compounds vs literature
│   ├── ceo_prediction_details.json                    <-- Extracted descriptors, features, and model outputs
│   └── ceo_family_analysis_report.md                  <-- In-depth analysis of O2- conductor vs Li corrector artifact
│
├── 03_other_ions_conductivity_tests/                  <-- Objective 3: Feasibility for Other Working Ions
│   ├── test_other_ions_empirical_results.csv          <-- Empirical test results across H+, O2-, F-, Na+
│   ├── mobile_ion_architectural_audit.json            <-- Feature-by-feature audit of Li-hardcoded dependencies
│   └── other_ions_feasibility_and_roadmap.md          <-- 5-step engineering roadmap to multi-carrier models
│
└── 04_rare_earth_and_family_coverage/                 <-- Objective 4: Family Coverage & Rare Earth Limitations
    ├── rare_earth_vs_non_re_metrics.csv               <-- Accuracy metrics for RE (N=94) vs Non-RE (N=198)
    ├── solid_electrolyte_families_coverage_matrix.csv <-- Master matrix of covered, underrepresented, & gap families
    └── rare_earth_limitations_report.md               <-- Physics of 4f electrons, redox instability, and limitations
```

---

## Executive Summary of Findings

### 1. OBLiEx v6 Corrector vs. Base Model Family Accuracy
- **Dataset Scope**: Evaluated across 292 verified experimental materials spanning 40 solid electrolyte families in OBLiEx.
- **Overall Impact**: The v6 Corrector slashes **MAE from 2.627 orders to 0.484 orders** (an **81.6% error reduction**), driving $R^2$ from $-0.588$ to **$+0.939$**.
- **Top Superionic Families**:
  - **LGPS**: MAE drops to **$0.114\text{ orders}$** (median error $0.085$ orders, $\sim 21\%$ relative error).
  - **Garnets**: MAE drops to **$0.217\text{ orders}$** (median error $0.165$ orders).
  - **Argyrodites**: MAE drops to **$0.264\text{ orders}$** (median error $0.154$ orders).
- **Poor Conductors & Oxides**: Base model overpredicted poor oxides by $>5.5$ orders; v6 corrector repaired errors by **$4.94\text{ orders}$** down to $0.65$ orders.

### 2. Tested Results for the CeO (Ceria / GDC) Family from COD
- **Tested Materials**: COD-1541472 ($\text{Ce}_{0.9}\text{Gd}_{0.1}\text{O}_{1.95}$, GDC-10), COD-1562990 (GDC-10 superstructure), COD-1562991 (GDC-20).
- **Physical Reality**: Ceria is an **oxygen ion ($\text{O}^{2-}$) conductor** used in intermediate-temperature SOFCs ($500 - 800^\circ\text{C}$, $\sigma \approx 0.05 - 0.1\text{ S/cm}$). At room temperature ($25^\circ\text{C}$), blocking grain boundaries and vacancy-dopant trapping produce high activation energy ($E_a \approx 1.10 - 1.25\text{ eV}$) and very low total DC conductivity ($\sigma_{300\text{K}} \approx 10^{-12} - 10^{-14}\text{ S/cm}$).
- **Base Model Success**: The Base Model predicted $E_a \approx 1.191 - 1.201\text{ eV}$ and $\sigma_{300\text{K}} \approx 1.5 - 2.2 \times 10^{-13}\text{ S/cm}$, **matching physical experimental literature within 1 order of magnitude**.
- **v6 Corrector Failure**: The v6 corrector pegged to **$1.795 \times 10^{-6}\text{ S/cm}$** ($1.8\text{ }\mu\text{S/cm}$), overestimating room-temperature conductivity by **7 orders of magnitude**. This is because the v6 corrector adds residual predictions to the fixed OBLiEx Li anchor ($-3.585\text{ }\log_{10}\text{ S/cm}$) instead of the base model prediction, making it an artifact when applied outside lithium conductors.

### 3. Conductivity for Other Working Ions ($H^+$, $O^{2-}$, $F^-$, $Na^+$)
- **Empirical Tests**:
  - Protons ($\text{BaZr}_{0.9}\text{Y}_{0.1}\text{O}_{2.68}$): Base predicted $E_a = 1.099\text{ eV}$, $\sigma = 7.9 \times 10^{-12}\text{ S/cm}$.
  - Sodium NASICON ($\text{Na-Li-Ti-Al-P-O}$): Base predicted $E_a = 0.418\text{ eV}$, $\sigma = 2.59\text{ S/cm}$.
- **Architectural Bottlenecks**: 22 feature descriptors in `predict_ionic_conductivity.py` are hardcoded to the `"Li"` string, and Larsen percolation is built on Li-Li distance cutoffs.
- **Roadmap**: Outlines a 5-step engineering upgrade to support arbitrary mobile carriers via dynamic site querying, Shannon radius cutoff scaling, and carrier charge ($z^2$) valence correction.

### 4. Family Coverage & Rare Earth Limitations
- **Coverage Status**: Garnets, Argyrodites, NASICONs, Perovskites, LGPS, and Phosphates are well-covered ($N \ge 10$). Halides, antiperovskites, and hydrides are underrepresented. Fluorite oxides, protonic perovskites, and sodium electrolytes represent critical gaps.
- **Rare Earth Accuracy**: Rare-earth compounds ($N = 94$) actually exhibit **lower MAE (0.361 orders) than non-rare-earth compounds (0.543 orders)** because the RE subset is dominated by highly ordered Garnets (52) and LLTO (25).
- **Physical Limitations**:
  1. *Strong $4f$ electron correlation*: Causes DFT bandgap and density-of-states inaccuracies.
  2. *Redox instability*: Cations like $\text{Ce}^{4+}, \text{Eu}^{3+}, \text{Sm}^{3+}, \text{Pr}^{4+}$ reduce at low voltages, introducing parasitic electronic leakage ($t_e > 0$) that causes battery shorting.
  3. *Structural role*: Heavy rare earths act as massive immobile framework scaffolding ($\text{CN} = 8 - 12$), never mobile carriers.
  4. *Data sparsity*: Training sets are overwhelmingly biased toward Lanthanum ($\text{La}$), leaving $\text{Pr, Sm, Tb, Yb}$ virtually unrepresented.
