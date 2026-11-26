# 📚 IonCast Feature Dictionary — All 343 Features

> **Source File**: `03_feature_engineering/Feature_Extraction_343.py`  
> **Class**: `SSEFeatureExtractor`  
> **Method**: `extract_from_composition(formula, properties_dict=None)`  
> **Feature Count**: 343 (enforced by `return features[:343]` at line 256)

> [!IMPORTANT]
> **DUAL PATHWAY NOTICE**: This dictionary documents the `SSEFeatureExtractor` (composition-based) pathway. The production inference script (`10_benchmarks/cpu/obliex_model_comparison_cpu.py`) uses **matminer + pymatgen CIF parsing** (~53 real structural features) padded to 343. See `FEATURE_DIMENSION_TRACE.md` for full dual-pathway documentation.

---

## Feature Families Overview

| Family | Count | Source | Code Lines |
|--------|-------|--------|-----------|
| 1. Basic Composition | 20 | Chemical formula → ElementalDatabase | 285–321 |
| 2. Ionization & Electron Affinity | 20 | ElementalDatabase IP/EA values | 323–345 |
| 3. Atomic Number & Period Statistics | 15 | ElementalDatabase atomic_num + period maps | 347–368 |
| 4. Pairwise Interactions | 60 | `_calculate_pairwise_features()` method | 370–373, 446–474 |
| 5. Binding & Stability Estimates | 25 | Composition-derived estimates | 131–144 |
| 6. Symmetry & Structural Estimates | 30 | Composition-derived estimates | 146–163 |
| 7. Electronic Structure Estimates | 40 | Composition-derived estimates or properties_dict | 165–187 |
| 8. Transport & Diffusion Estimates | 40 | Composition-derived estimates | 189–212 |
| 9. Mechanical & Thermodynamic | 30 | Composition-derived estimates | 214–232 |
| 10. Stability & Compatibility | 33 | Composition-derived estimates | 234–254 |
| **TOTAL** | **313** | (Padded to 343 internally) | — |

> **Note**: Total from families = 313. The code calls `return features[:343]` — features beyond index 312 default to `_estimate_feature()` fallback values. The exact truncation/padding logic is in lines 376–388.

---

## Family 1: Basic Composition Features (20 features, IDs F001–F020)

**Source**: Chemical formula parsed by `_parse_formula()` (lines 391–405) using `re.findall(r'([A-Z][a-z]?)(\d*)', formula)` → weighted by stoichiometric counts  
**Library**: `ElementalDatabase` (built-in, lines 30–72)  
**Calculation Pattern**: `weighted_value = property_list[i] * stoich_count[i]`, then `mean / std / min / max / range` over stoichiometry-weighted lists  
**Units**: See per-feature rows below  
**Transformation**: None (raw computed values)  
**Model Usage**: Both Model 1 (Ea) and Model 2 (A)

| Feature ID | Feature Name | Calculation | Units | Code Line | Status |
|-----------|-------------|-------------|-------|-----------|--------|
| F001 | `num_elements` | `len(elements)` | Unitless | 286 | Active |
| F002 | `num_atoms` | `sum(counts.values())` | Unitless | 287 | Active |
| F003 | `atomic_mass_mean` | `mean(mass_i * count_i) / mean(counts)` | g/mol | 301 | Active |
| F004 | `atomic_mass_std` | `std(mass_i * count_i) / mean(counts)` | g/mol | 302 | Active |
| F005 | `atomic_mass_min` | `min(mass_i * count_i) / min(counts)` | g/mol | 303 | Active |
| F006 | `atomic_mass_max` | `max(mass_i * count_i) / max(counts)` | g/mol | 304 | Active |
| F007 | `atomic_mass_range` | `mass_max - mass_min` | g/mol | 305 | Active |
| F008 | `atomic_radius_mean` | `mean(radius_i * count_i) / mean(counts)` | Å | 307 | Active |
| F009 | `atomic_radius_std` | `std(radius_i * count_i) / mean(counts)` | Å | 308 | Active |
| F010 | `atomic_radius_min` | `min(radius_i * count_i) / min(counts)` | Å | 309 | Active |
| F011 | `atomic_radius_max` | `max(radius_i * count_i) / max(counts)` | Å | 310 | Active |
| F012 | `atomic_radius_range` | `radius_max - radius_min` | Å | 311 | Active |
| F013 | `electronegativity_mean` | `mean(EN_i * count_i) / mean(counts)` | Pauling | 313 | Active |
| F014 | `electronegativity_std` | `std(EN_i * count_i) / mean(counts)` | Pauling | 314 | Active |
| F015 | `electronegativity_min` | `min(EN_i * count_i) / min(counts)` | Pauling | 315 | Active |
| F016 | `electronegativity_max` | `max(EN_i * count_i) / max(counts)` | Pauling | 316 | Active |
| F017 | `electronegativity_range` | `EN_max - EN_min` | Pauling | 317 | Active |
| F018 | `valence_mean` | `mean(valence_i * count_i) / mean(counts)` | Unitless | 319 | Active |
| F019 | `valence_std` | `std(valence_i * count_i) / mean(counts)` | Unitless | 320 | Active |
| F020 | `valence_sum` | `sum(valence_i * count_i)` | Unitless | 321 | Active |

---

## Family 2: Ionization & Electron Affinity Features (20 features, IDs F021–F040)

**Source**: ElementalDatabase IP (ionization potential) and EA (electron affinity) values  
**Calculation Pattern**: Same weighted statistics as Family 1  
**Units**: eV  
**Code Lines**: 323–345

| Feature ID | Feature Name | Calculation | Units | Code Line | Status |
|-----------|-------------|-------------|-------|-----------|--------|
| F021 | `ionization_potential_mean` | `mean(IP_i * count_i) / mean(counts)` | eV | 324 | Active |
| F022 | `ionization_potential_std` | `std(IP_i * count_i) / mean(counts)` | eV | 325 | Active |
| F023 | `ionization_potential_min` | `min(IP_i * count_i) / min(counts)` | eV | 326 | Active |
| F024 | `ionization_potential_max` | `max(IP_i * count_i) / max(counts)` | eV | 327 | Active |
| F025 | `ionization_potential_range` | `IP_max - IP_min` | eV | 328 | Active |
| F026 | `electron_affinity_mean` | `mean(EA_i * count_i) / mean(counts)` | eV | 330 | Active |
| F027 | `electron_affinity_std` | `std(EA_i * count_i) / mean(counts)` | eV | 331 | Active |
| F028 | `electron_affinity_min` | `min(EA_i * count_i) / min(counts)` | eV | 332 | Active |
| F029 | `electron_affinity_max` | `max(EA_i * count_i) / max(counts)` | eV | 333 | Active |
| F030 | `electron_affinity_range` | `EA_max - EA_min` | eV | 334 | Active |
| F031 | `electronegativity_variance` | `np.var(EN_weighted_list)` | Pauling² | 336 | Active |
| F032 | `electronegativity_weighted` | `sum(EN_i * count_i) / total_atoms` | Pauling | 337 | Active |
| F033 | `polarity_index` | `EN_max - EN_min` (same as range) | Pauling | 338 | Active |
| F034 | `hardness_estimate` | `mean(EN)² × mean(atomic_num) / 100` | Arbitrary | 339 | Active |
| F035 | `softness_estimate` | `1 / (hardness_estimate + 0.1)` | Arbitrary | 340 | Active |
| F036 | `polarizability_estimate` | `sum(radius_i * count_i)² / total_atoms` | Å² | 341 | Active |
| F037 | `reduced_mass` | `mean(mass_i * count_i)` | g/mol | 342 | Active |
| F038 | `group_number_mean` | `mean(atomic_num_i * count_i) / 10` | Proxy | 343 | Active |
| F039 | `period_number_mean` | `mean(atomic_num_i * count_i) / 20` | Proxy | 344 | Active |
| F040 | `block_diversity` | `len(set(_get_block(e) for e in elements))` | Count | 345 | Active |

---

## Family 3: Atomic Number & Period Statistics (15 features, IDs F041–F055)

**Source**: ElementalDatabase atomic numbers + `_get_period()` / `_get_group()` lookup maps  
**Code Lines**: 347–368

| Feature ID | Feature Name | Calculation | Units | Code Line | Status |
|-----------|-------------|-------------|-------|-----------|--------|
| F041 | `atomic_num_mean` | `mean(Z_i * count_i) / mean(counts)` | Unitless | 348 | Active |
| F042 | `atomic_num_std` | `std(Z_i * count_i) / mean(counts)` | Unitless | 349 | Active |
| F043 | `atomic_num_min` | `min(Z_i * count_i) / min(counts)` | Unitless | 350 | Active |
| F044 | `atomic_num_max` | `max(Z_i * count_i) / max(counts)` | Unitless | 351 | Active |
| F045 | `atomic_num_range` | `Z_max - Z_min` | Unitless | 352 | Active |
| F046 | `period_mean` | `mean(_get_period(e) for e in elements)` | Unitless | 355 | Active |
| F047 | `period_std` | `std(_get_period(e) for e in elements)` | Unitless | 356 | Active |
| F048 | `period_min` | `min(_get_period(e) for e in elements)` | Unitless | 357 | Active |
| F049 | `period_max` | `max(_get_period(e) for e in elements)` | Unitless | 358 | Active |
| F050 | `group_variance` | `var(_get_group(e) for e in elements)` | Unitless | 361 | Active |
| F051 | `electronegativity_fraction_diff` | `(EN_max - EN_min) / mean(EN)` if mean>0 else 0 | Unitless | 362–364 | Active |
| F052 | `atomic_density_indicator` | `mean(Z) / mean(radius)` | Å⁻¹ | 365 | Active |
| F053 | `nuclear_charge_sum` | `sum(Z_i * count_i for all elements)` | Unitless | 366 | Active |
| F054 | `electron_count_sum` | Same as `nuclear_charge_sum` (neutral atom assumption) | Unitless | 367 | Active |
| F055 | `shell_count_max` | `int(log10(max(Z*count))) + 1` | Unitless | 368 | Active |

---

## Family 4: Pairwise Interaction Features (60 features, IDs F056–F115)

**Source**: `_calculate_pairwise_features()` method (lines 446–474)  
**Input**: All unique pairs from `combinations(elements, 2)`  
**Calculation per pair**: 3 sub-features → EN difference, radius ratio, interaction strength  
**Code Lines**: 370–373, 446–474

| Feature ID | Feature Name | Calculation | Code Line |
|-----------|-------------|-------------|-----------|
| F056–F115 | `pair_interaction_0` through `pair_interaction_59` | For each element pair (e1,e2): `abs(EN1-EN2)`, `radius1/(radius2+0.01)`, `(EN_diff²)*(count1*count2)` | 459–468 |

> **Note**: If fewer than 20 pairs exist (< 20 elements), remaining features padded with `0.0` (line 470–472).

---

## Families 5–10: Estimate Features (IDs F116–F313, padded to F343)

**Source**: `_estimate_feature()` fallback method (lines 476–504) or `properties_dict` overrides  
**Calculation**: Returns hardcoded default values or composition-proxy estimates  
**TRACEABILITY NOTE**: These features (F116 onward) are **estimates or defaults**, not calculated from structural data. They may significantly reduce model interpretability for materials outside the training distribution.

| Feature ID Range | Family | Count | Key Features |
|-----------------|--------|-------|-------------|
| F116–F140 | Binding & Stability Estimates | 25 | `average_binding_energy`, `ionic_index`, `covalent_index`, `metallic_character_index` |
| F141–F170 | Symmetry & Structural Estimates | 30 | `lattice_parameter_a_estimate` (default 5.0 Å), `unit_cell_volume_estimate`, `goldschmidt_tolerance` |
| F171–F210 | Electronic Structure Estimates | 40 | `band_gap_estimate` (default 3.5 eV), `fermi_level_estimate`, `dielectric_constant_estimate` |
| F211–F250 | Transport & Diffusion Estimates | 40 | `ionic_radius_mean`, `migration_barrier_estimate`, `ionic_conductivity_estimate` |
| F251–F280 | Mechanical & Thermodynamic | 30 | `bulk_modulus_estimate` (default 80 GPa), `debye_temperature` (default 300 K), `poisson_ratio_estimate` (default 0.25) |
| F281–F313 | Stability & Compatibility | 33 | `formation_energy_estimate` (default -2.0 eV), `electrochemical_stability_window_cathode` |
| F314–F343 | Overflow / Default padding | 30 | Default 0.0 from `_estimate_feature()` |

---

## ElementalDatabase Coverage

The built-in elemental database covers **30 elements** (lines 35–66):

`H, Li, B, C, N, O, F, Na, Mg, Al, Si, P, S, Cl, Ca, Sc, Ti, Zn, Ga, Ge, As, Se, Br, Sr, Y, Zr, Ag, I, Ba, Hf`

> [!WARNING]
> Elements **not in this database** (e.g., La, Ce, Ta, W, Pt, most lanthanides and actinides) return `0` for all elemental properties via `get_property()` fallback at line 71. This can produce misleading feature values for materials containing these elements.

---

## How to Generate Feature Dictionary CSV

```powershell
python IonCast_Project/tools/extract_feature_dictionary.py
# Output: IonCast_Project/FEATURE_DICTIONARY.csv
```
