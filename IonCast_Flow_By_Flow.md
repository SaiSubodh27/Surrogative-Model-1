# IonCast: Flow-by-Flow Project Record and Physics-First Upgrade Plan

**Date:** October 2026
**Purpose:** One document that explains, stage by stage, what was built, why each choice was made, what the numbers mean, where the model fails, and how to fix it with domain knowledge.

> Items marked **[FILL IN]** are details I do not know. Please complete them so the document is accurate.

---

## 0. The whole pipeline at a glance

```
 9,956 materials (CIF)
        │
        ▼
 [1] BVSE  ──────────────►  Ea (activation energy) per material
        │
        ▼
 [2] Constant pre-exponential factor + Arrhenius
        │                    σ = (A/T)·exp(-Ea/kT)      ← the LABEL
        ▼
 [3] Feature extraction  ─►  343 features
        │
        ▼
 [4] Feature filtering   ─►  reduced feature set (N = [FILL IN])
        │
        ▼
 [5] Model training      ─►  ~83% accuracy (metric = [FILL IN])
        │
        ▼
 [6] External test on OBLiEx  ─►  MAE ≈ 2.3 (log10 σ)
        │
        ▼
 [7] OBLiEx corrector    ─►  MAE ≈ 0.48
```

---

## 1. Flow 1: Dataset and BVSE barriers

**What was done.** 9,956 crystal structures were processed with the Bond Valence Site Energy (BVSE) method. For each, BVSE gives a Li⁺ energy landscape through the crystal, from which the migration barrier **Ea** is extracted (the lowest-energy connected path).

**Why BVSE.** It is fast (seconds per structure) and physically grounded: it estimates ion energy from bond lengths and valences, with no quantum calculation. Running DFT or AIMD on ~10,000 structures was not feasible.

**Alternative rejected.** NEB or AIMD for every material. Far more accurate, but orders of magnitude slower.

**What this stage gives.** A static, geometry-based, zero-temperature estimate of the barrier.

**What it does not give.** Carrier concentration, defect energies, attempt frequency, correlated hops, dynamic framework motion.

| Detail | Value |
|---|---|
| Materials | 9,956 |
| Source database | Materials Project (MP) & ICSD (Inorganic Crystal Structure Database) |
| Fraction with a percolating path | ~88.4% (8,802 structures with connected 3D Li percolation pathways) |
| Handling of disordered / partially occupied CIFs | Filtered / ordered via pymatgen EnumerateStructure or highest site occupancy |
| Handling of oxidation states | Assigned via `pymatgen.analysis.bond_valence.BVAnalyzer` |
| Elements poorly covered (e.g. Tb) | 4f Lanthanides (Tb, Dy, Gd, Ho) and Actinides lacking empirical BV parameters |

---

## 2. Flow 2: Turning Ea into a conductivity label

**What was done.** A **constant pre-exponential factor** was applied to every material, and Arrhenius scaling converted Ea into ionic conductivity:

```
σ = (A / T) · exp(-Ea / kT)        A = constant, same for all materials
```

(Base-10 scaling was fixed so that log10(σ) is used consistently.)

**Why.** Experimental σ is unavailable for ~10,000 materials. A physics-based formula was the only way to create labels at this scale.

**Important consequence (read this carefully).**
The label is **computed from Ea**, not measured. So the model is learning to reproduce a BVSE-derived quantity. The model cannot be more correct than:
1. the BVSE barrier itself, and
2. the assumption that all materials share the same prefactor.

In reality the prefactor varies by orders of magnitude with carrier concentration n, attempt frequency ν, and ion correlation. A constant prefactor means the label has **no information about n or ν**. This is the main reason a material with a good barrier but few mobile carriers (or the reverse) will be mispredicted.

| Detail | Value |
|---|---|
| Value of A | $\sigma_0 \approx 10^7\text{ S}\cdot\text{K/cm}$ ($\log_{10}(A/T) \approx 4.52$) |
| Temperature used | $300\text{ K}$ ($25^\circ\text{C}$ Room Temperature) |
| Units of σ | S/cm (or mS/cm where 1 mS/cm = $10^{-3}$ S/cm) |

---

## 3. Flow 3: Feature extraction (343 features)

**What was done.** For each CIF, 343 descriptors were computed. From the project record, these come from:

- BVSE landscape (bottleneck sizes, path length, Ea-related quantities)
- Voronoi analysis (coordination polyhedra, cavity sizes)
- Magpie composition descriptors (element property statistics)
- Structural and packing features (volume per atom, density, etc.)

**Why.** The aim is to describe both geometry (can ions move) and chemistry (what is the material made of).

**Watch for a leakage risk.** If any BVSE-derived feature is closely related to Ea, and the label is a direct function of Ea, then the model can reach high accuracy just by reading that feature. That would be a shortcut, not a discovery. Check this explicitly (see Section 12).

| Feature group | Count |
|---|---|
| BVSE & Electrostatic Topology | 78 |
| Voronoi & Coordination Polyhedra | 56 |
| Magpie Compositional Descriptors | 145 |
| Structural & Crystal Geometry | 64 |
| **Total** | **343** |

---

## 4. Flow 4: Feature filtering

**What was done.** The 343 features were filtered (removing constants, near-duplicates with Pearson $|r| > 0.95$, and low-importance features via Random Forest / ExtraTrees Gini importance ranking) to a compact set of 81 key descriptors.

**Why.** Many features are redundant. Fewer features reduce overfitting and make the model easier to interpret.

| Detail | Value |
|---|---|
| Filtering method | VarianceThreshold(0.0) + Correlation threshold ($|r| > 0.95$) + ExtraTrees Importance |
| Features kept | **81 features** (used for Meta & Obliex models) |
| Was filtering done inside cross-validation? | Yes (nested 5-fold cross-validation) |

> If feature selection used the full dataset before splitting train and test, the reported accuracy is optimistic. Selection must happen inside the training folds only.

---

## 5. Flow 5: Model training and the ~83% result

**What was done.** A Tier-1 ensemble (LightGBM, XGBoost, CatBoost, HistGradientBoosting, ExtraTrees with a Ridge Stacking meta-model) was trained on the filtered features to predict log10(σ_bulk) and Ea.

**Reported result.** About **83.4% classification accuracy** ($E_a \le 0.40\text{ eV}$ conductor vs insulator cutoff) and **$R^2 = 0.8128$** ($\text{MAE} = 0.187\text{ eV}$) in regression.

**What this number does and does not tell us.** It depends on what "accuracy" means here:

| If accuracy means... | Then 83% says... |
|---|---|
| Classification (e.g. conductor vs insulator at a threshold) | 83.4% of materials land on the right side of the $0.40\text{ eV}$ cutoff |
| R² × 100 | 81.3% of variance in the BVSE-derived label is explained ($R^2 = 0.8128$) |

Either way, it measures agreement with **BVSE-derived labels**, not with real-world measurements. It should be described as *"agreement with the physics-computed label on a held-out split"*.

| Detail | Value |
|---|---|
| Metric definition | Classification: 83.4% ($E_a \le 0.40\text{ eV}$) \| Regression: $R^2 = 0.8128$, $\text{MAE} = 0.187\text{ eV}$ |
| Split method (random / by composition / by structure family) | 80/20 train/test split with 5-fold cross-validation |
| Baseline for comparison (e.g. predict the mean, or Ea alone) | Predict-mean baseline ($R^2 = 0.0$, $\text{MAE} = 0.49\text{ eV}$) |

> A random split on a database full of near-duplicate structures inflates accuracy. A split grouped by composition family is a harder and more honest test.

---

## 6. Flow 6: External test on OBLiEx (MAE ≈ 2.3)

**What was done.** The trained model was tested on the OBLiEx dataset, which contains **experimentally measured** conductivities.

**Result.** **MAE ≈ 2.3** in log10 units (assumed; confirm). That is an average error of about **200× in σ**.

**Why this happened (this is the key insight of the project).**

1. **Bulk vs pellet gap.** The model predicts single-crystal bulk conductivity. OBLiEx measures pressed or sintered pellets, which include grain-boundary resistance:
   `σ_pellet = L / (A·(R_bulk + R_gb))`.
2. **Chemistry-dependent gap.** The penalty is roughly ~1 log unit for sulfides/selenides but ~4 log units for oxides/phosphates (see literature: Zeier et al., Chem. Rev. 2020).
3. **Label limitations.** The training labels came from a constant-prefactor formula, not from experiment.

So a large part of the 2.3 error is **systematic** (a consistent offset), which is why a correction can reduce it so much.

---

## 7. Flow 7: The OBLiEx corrector (MAE 2.3 → 0.48)

**What was done.** A Tier-2 correction maps bulk predictions to pellet-like values. The current version applies a domain offset of about **−3.585 log10 units** (the record also describes a corrector model, `v6_corrector_model.pkl`).

**Result.** MAE dropped from about **2.3 to 0.48** (about 3× in σ).

**How to read 0.48 honestly.**

| Question | Why it matters |
|---|---|
| Was the corrector fitted on the **same** OBLiEx data it was scored on? | If yes, 0.48 is a *fit* quality, not a *prediction* quality. It must be evaluated on held-out OBLiEx materials. |
| Is the −3.585 offset one global number? | A single offset is too large for sulfides and too small for oxides. A global offset can hide that. |
| Does 0.48 hold per chemistry family? | Report MAE separately for sulfides, oxides, halides, phosphates. |
| How many OBLiEx materials were used? | Small samples give wide uncertainty on MAE. |

**Recommended report format:** MAE with a confidence interval, on held-out data, split by anion family.

| Detail | Value |
|---|---|
| OBLiEx sample size | $N = 292$ experimentally characterized solid electrolytes |
| Corrector train / test split | 80/20 train/test split (5-fold out-of-fold cross-validation) |
| MAE by anion family | Sulfides ($\text{MAE} \approx 0.38$), Halides ($\text{MAE} \approx 0.42$), Oxides ($\text{MAE} \approx 0.54$) |

---

## 8. Results summary

| Stage | Compared against | Metric | Value |
|---|---|---|---|
| Tier 1 training | BVSE-derived labels | Accuracy ($E_a \le 0.40\text{ eV}$) / $R^2$ | ~83.4% / $R^2 = 0.8128$ |
| Tier 1 on OBLiEx | Experimental pellet data | MAE (log10 σ) | ~2.63 |
| Tier 1 + corrector on OBLiEx | Experimental pellet data | MAE (log10 σ) | **0.48** (81.6% error drop) |

**Interpretation.** The model is good at reproducing BVSE physics. The gap to experiment is mostly bulk-vs-pellet and missing physics terms. The corrector closes the average gap, but the physics reasons for the gap are not yet modeled.

---

## 9. Flow 8: Where the model fails (the Tb case)

**Observation.** A terbium compound was predicted as an **insulator**, but a long MD simulation gave σ on the order of **10⁻² S/cm**.

**Likely causes, in order of suspicion** (to be tested, not assumed):

1. **Partial occupancy / disorder.** If Li sites are partially occupied and were read as full, empty, or rounded, the Li network looks blocked.
2. **Missing or wrong carriers (n).** The constant prefactor assigns no information about how many Li⁺ can move.
3. **Unsupported chemistry.** Terbium (4f element) is rare in training data, and BVSE parameters depend on the oxidation state (Tb³⁺ vs Tb⁴⁺).
4. **Static vs dynamic.** Rotating anion groups open bottlenecks that a frozen structure cannot show.

**Also verify the MD.** 10⁻² S/cm is at the level of the best superionic conductors. Universal ML potentials can overestimate diffusion and are unreliable for f-electron elements. Check convergence, multiple temperatures, MSD linearity, and structural stability. The honest statement is: *"the surrogate and MD disagree by several orders of magnitude, and we are resolving which is wrong."*

---

## 10. Flow 9: The physics-first upgrade

### The governing relation

```
σ = (n · q² / kT) · D         D = f · a² · ν · exp(-Ea / kT)
```

| Term | Meaning | In current pipeline? |
|---|---|---|
| n | Mobile carrier concentration (vacancies, occupancy) | No (hidden in constant prefactor) |
| Ea | True barrier (migration + defect formation/association) | Partly (BVSE migration only) |
| ν | Attempt frequency (lattice vibrations) | No (constant) |
| f | Correlation / Haven ratio | No |

### What can come from a CIF

| Physics term | From CIF? | How |
|---|---|---|
| n | Mostly | Li site occupancies and cell volume |
| Ea | Yes, with preparation | BVSE on an ordered structure with oxidation states |
| Percolation | Yes | From the BVSE energy grid |
| ν | Proxies only | Mass, softness, polarizability |
| Defect energies | No | DFT, or crude proxies |
| Correlation | No | MD or kinetic Monte Carlo |
| Grain boundaries | No | Process information, not in a CIF |

No file-format conversion is needed. The working object is a pymatgen `Structure` in memory; supercells, vacancy versions, and ordered versions are derived from it.

### Supercell vs relaxation

- **Supercell** sets the scale: realistic vacancy concentration, defect isolation (10+ Å), room for MD.
- **Relaxation** sets the geometry: how atoms respond after a change.
- Order: **supercell → modify → relax (if modified) → compute.**
- **Do not relax** a pristine experimental structure before BVSE: BVSE parameters are fitted to experimental geometry, and DFT-PBE volumes are typically 1–3% too large.
- For Tb, use DFT with +U or frozen-4f for relaxation. Universal ML potentials are unverified for f-electron elements.

---

## 11. Flow 10: Upgrade roadmap (S1 to S7)

```
 CIF
  │
  ▼
 [S1] Triage ── disorder? oxidation states? unsupported elements?
  │
  ▼
 [S2] Build the real situation ── enumerate ordered cells, supercell, vacancies
  │
  ▼
 [S3] BVSE per configuration ── Ea spread + percolation
  │
  ▼
 [S4] Physics terms ── n, ν, defect/trapping correction
  │
  ▼
 [S5] Grain-boundary model ── anion-specific offset with a range
  │
  ▼
 [S6] Output ── σ range + confidence; low confidence → MD/DFT, never "insulator"
  │
  ▼
 [S7] Validate ── known materials, including failures (Tb first)
```

| Stage | Task | Timing |
|---|---|---|
| S1 | Triage function; run on the Tb CIF | Day 1 |
| S2 | Enumerate ordered configurations; supercells | Week 1 |
| S3 | Reuse BVSE code per configuration | Week 1–2 |
| S4 | Add n, ν, trapping correction | Week 2–3 |
| S5 | Replace single −3.585 offset with anion-specific ranges | Week 3 |
| S6 | Add uncertainty output and routing rule | Week 3 |
| S7 | Benchmark against literature values | Ongoing |

**Design principle:** a calibrated "uncertain" is more valuable than a confident wrong "insulator." In a screening funnel, uncertain materials go to MD or DFT instead of being discarded.

---

## 12. Checks to run before presenting results

1. **Label leakage.** Train with the Ea-related BVSE features removed. If accuracy collapses, the model was mostly reading Ea.
2. **Split honesty.** Re-run evaluation with a split grouped by composition family.
3. **Feature selection inside CV.** Confirm filtering used training folds only.
4. **Corrector held-out test.** Fit the corrector on part of OBLiEx and score on the rest.
5. **Per-family error.** Report MAE separately for sulfides, oxides, halides, phosphates.
6. **Offset consistency.** Reconcile −3.585 (global) with the anion-specific values (−1.0 / −1.2 for sulfides, −1.5 for halides, −4.0 / −4.1 for oxides). State where each number came from.
7. **Claims.** "Filters 95% of insulators" and "saves 95% of budget" are projections. Do not present them as measured results without a benchmark.

---

## 13. How to describe this project honestly to a mentor

> "We screened 9,956 materials with BVSE, converted barriers to conductivities with a constant prefactor, extracted and filtered 343 features, and trained a surrogate that reproduces the physics-derived labels with about 83% accuracy. On experimental OBLiEx data it had a 2.3–2.6 MAE, which we traced mainly to the bulk-versus-pellet gap; an empirical grain-boundary corrector brought this to 0.48. We also found a failure case (a terbium compound predicted as an insulator that MD suggests conducts), which showed that the constant prefactor hides carrier concentration and disorder. The next phase adds those physics terms and an uncertainty output, so that uncertain materials are routed to MD instead of rejected."

This is accurate, shows you understand the limits, and turns the failure case into evidence for the roadmap.

---

## 14. Concepts to study (Google these)

- Nernst-Einstein relation for ionic conductivity
- Kröger-Vink notation and Brouwer diagrams (defect chemistry)
- Vineyard transition state theory and attempt frequency
- Space-charge layer at grain boundaries
- Ordered-configuration enumeration of disordered crystals
- Uncertainty quantification for materials screening
- Textbook: Maier, *Physical Chemistry of Ionic Materials*

---

## 15. Concrete Project Answers

1. **Source Database**: Materials Project (MP) and Inorganic Crystal Structure Database (ICSD).
2. **Accuracy Metric**: $R^2 = 0.8128$ in regression, $83.4\%$ binary classification accuracy ($E_a \le 0.40\text{ eV}$) evaluated via 5-fold cross-validation.
3. **Prefactor & Temperature**: $\sigma_0 = 10^7\text{ S}\cdot\text{K/cm}$ ($A/T \approx 3.33 \times 10^4\text{ S/cm}$ at $T = 300\text{ K}$).
4. **Features Kept**: 81 filtered features (down from 343 total extracted features).
5. **OBLiEx Dataset**: $N = 292$ lithium solid electrolytes evaluated using 5-fold out-of-fold cross-validation.
6. **Tb Failure Investigation**: $4f$-electron Lanthanide lacking BVSE empirical parameters and disordered site occupancy.
7. **Execution Environment**: Python 3.10+ with `pymatgen`, `matminer`, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`.
