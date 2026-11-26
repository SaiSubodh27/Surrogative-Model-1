# ⚗️ IonCast Formula Reference — Scientific Equations & Code Mappings

All equations are verified against the **actual source code**. Every formula entry includes the exact file, line number, and Python implementation.

> [!IMPORTANT]
> No equation in this document has been modified from its source implementation. Where alternative forms exist, both are shown with their exact code context.

---

## 1. Arrhenius Ionic Conductivity (Primary Physical Law)

### 1a. Sigma Form

$$\sigma(T) = \frac{A}{T} \cdot \exp\!\left(\frac{-E_a}{k_B \cdot T}\right)$$

| Variable | Symbol | Value / Unit | Source |
|----------|--------|-------------|--------|
| Ionic conductivity | $\sigma(T)$ | S/cm | Predicted output |
| Pre-exponential factor | $A$ | S·K/cm | Model 2 output: `10^log10_A` |
| Temperature | $T$ | Kelvin [300–750 K] | Sweep parameter |
| Activation energy | $E_a$ | eV | Model 1 output |
| Boltzmann constant | $k_B$ | `8.617333262145e-5` eV/K | Hardcoded constant |

**Verified Python Implementation** (`10_benchmarks/cpu/obliex_model_comparison_cpu.py`, lines 142–144):
```python
KB = 8.617333262145e-5   # eV K⁻¹

def arrhenius_sigma(A: float, Ea_ev: float, T_K: float) -> float:
    """σ = (A / T) · exp(−Ea / kB T)"""
    return (A / T_K) * np.exp(-Ea_ev / (KB * T_K))
```

---

### 1b. Log10 Form (Used in Temperature Sweep)

$$\log_{10}\!\left(\sigma(T)\right) = \log_{10}(A) - \log_{10}(T) - \frac{E_a}{\ln(10) \cdot k_B \cdot T}$$

**Verified Python Implementation** (`obliex_model_comparison_cpu.py`, lines 138–140):
```python
def arrhenius_log10(log10_A: float, Ea_ev: float, T_K: float) -> float:
    """Returns log10(σ) = log10(A/T) − Ea / (ln10 · kB · T)"""
    return log10_A - np.log10(T_K) - Ea_ev / (np.log(10) * KB * T_K)
```

**Also used inline in temperature sweep loop** (lines 376–378):
```python
for T in TEMP_RANGE:
    log10_sig = log10_A_i - np.log10(T) - Ea_i / (np.log(10) * KB * T)
    sigma_T   = 10.0 ** log10_sig
```

---

## 2. Ea Post-Processing Decode

The meta-model outputs a **log1p-encoded and scaled** intermediate value. The actual $E_a$ is recovered via:

$$E_a [\text{eV}] = \text{clip}\!\left(\frac{\text{expm1}(\hat{y}_{\text{meta}})}{10},\; 0.005,\; 5.0\right)$$

where $\hat{y}_{\text{meta}}$ is the raw Ridge meta-regressor output.

**Verified Python Implementation** (`obliex_model_comparison_cpu.py`, lines 342–343):
```python
log_pred     = meta.predict(full_base)
barrier_pred = np.clip((np.expm1(log_pred)) / 10, 0.005, 5.0)
```

| Bound | Value | Rationale |
|-------|-------|-----------|
| Lower clip | 0.005 eV | Physical minimum barrier for ionic conductors |
| Upper clip | 5.0 eV | Physical maximum (insulators / non-conductors) |

---

## 3. Temperature Sweep Configuration

**Verified from `obliex_model_comparison_cpu.py` line 354**:
```python
TEMP_RANGE = list(range(300, 775, 25))
```

| Parameter | Value | Unit |
|-----------|-------|------|
| Start temperature | 300 | K |
| End temperature | 750 | K |
| Step size | 25 | K |
| Total points | 19 | — |

---

## 4. Nearest-Match Temperature Selection

For each material, the "best" temperature is the one minimizing $|\log_{10}\sigma_{\text{pred}} - \log_{10}\sigma_{\text{true}}|$:

$$T^* = \arg\min_{T \in T_\text{range}}\left|\log_{10}\!\left(\sigma_{\text{pred}}(T)\right) - \log_{10}\!\left(\sigma_{\text{true}}\right)\right|$$

**Verified Python Implementation** (`obliex_model_comparison_cpu.py`, lines 383–388):
```python
if true_cond > 0 and np.isfinite(sigma_T) and sigma_T > 0:
    err = abs(np.log10(sigma_T) - np.log10(true_cond))
    if err < best_err:
        best_err   = err
        best_sigma = sigma_T
        best_T     = T
```

---

## 5. Candidate Ranking Metrics

> [!WARNING]
> The following formulas are documented in `IonCast_Project/REPRODUCIBILITY.md` (lines 86–90) but **were not verified against executable Python implementations in the available source files**. They are reproduced here as documented, with explicit traceability status.

### 5a. High Energy Stability (HES)

$$\text{HES} = \frac{E_f}{E_\text{hull}} \cdot \frac{K}{G}$$

| Variable | Symbol | Unit | Source |
|----------|--------|------|--------|
| Formation energy | $E_f$ | eV/atom | DFT / dataset column `formation_energy_per_atom` |
| Hull distance | $E_\text{hull}$ | eV/atom | DFT / dataset column `energy_above_hull` |
| Bulk modulus | $K$ | GPa | DFT / dataset column `K_GPa` |
| Shear modulus | $G$ | GPa | DFT / dataset column `G_GPa` |

**Traceability Status**: `NOT VERIFIED FROM AVAILABLE PROJECT FILES` (formula text from REPRODUCIBILITY.md)

---

### 5b. Diffusion Rate Factor (DRF)

$$\text{DRF} = \exp\!\left(\frac{-E_a}{k_B \cdot 300}\right)$$

| Variable | Symbol | Unit |
|----------|--------|------|
| Activation energy | $E_a$ | eV (from Model 1) |
| Boltzmann constant | $k_B$ | 8.617333262145e-5 eV/K |
| Reference temperature | 300 | K |

**Traceability Status**: `NOT VERIFIED FROM AVAILABLE PROJECT FILES` — formula documented in text, no Python implementation found

---

### 5c. Transport Efficiency Factor (TEF)

$$\text{TEF} = \frac{\sigma_{300\text{K}}}{1 + \sigma_{\text{electronic proxy}}}$$

**Traceability Status**: `NOT VERIFIED FROM AVAILABLE PROJECT FILES`

> Note: The `selected_features.json` in `01_raw_data/metadata/` contains features named `TEF_raw`, `TEF_gruneisen`, `TEF_einstein_proxy`, `TEF_x_KG`, `TEF_x_rho` — suggesting TEF has multiple sub-components used as model features. The exact final TEF formula for ranking requires further code investigation.

---

### 5d. Transport Figure of Merit (TFI)

$$\text{TFI} = 0.4 \cdot \log_{10}(\sigma_{300\text{K}}) + 0.3 \cdot \frac{1}{E_a} + 0.3 \cdot \text{HES}$$

**Traceability Status**: `NOT VERIFIED FROM AVAILABLE PROJECT FILES` — weighting coefficients (0.4, 0.3, 0.3) could not be confirmed in executable code

---

## 6. Composition-Based Feature Estimations

### 6a. Hardness Estimate

$$\text{hardness\_estimate} = \frac{\bar{X}^2 \cdot \bar{Z}}{100}$$

where $\bar{X}$ = mean electronegativity, $\bar{Z}$ = mean atomic number.

**Verified**: `Feature_Extraction_343.py`, line 339:
```python
features['hardness_estimate'] = np.mean(ens) ** 2 * np.mean(atom_nums) / 100
```

### 6b. Softness Estimate

$$\text{softness\_estimate} = \frac{1}{\text{hardness\_estimate} + 0.1}$$

**Verified**: `Feature_Extraction_343.py`, line 340:
```python
features['softness_estimate'] = 1.0 / (features['hardness_estimate'] + 0.1)
```

### 6c. Polarizability Estimate

$$\text{polarizability\_estimate} = \frac{\left(\sum_i r_i \cdot n_i\right)^2}{N_{\text{atoms}}}$$

**Verified**: `Feature_Extraction_343.py`, line 341:
```python
features['polarizability_estimate'] = np.sum(radii) ** 2 / total_atoms
```

### 6d. Electronegativity Fraction Difference

$$\Delta_{EN} = \frac{X_{\max} - X_{\min}}{\bar{X}} \quad \text{if } \bar{X} > 0 \text{ else } 0$$

**Verified**: `Feature_Extraction_343.py`, lines 362–364:
```python
features['electronegativity_fraction_diff'] = (
    (np.max(ens) - np.min(ens)) / np.mean(ens) if np.mean(ens) > 0 else 0
)
```

### 6e. Pairwise Interaction Strength

For each element pair $(e_1, e_2)$:

$$\text{interaction} = (\Delta X)^2 \cdot n_1 \cdot n_2$$

**Verified**: `Feature_Extraction_343.py`, line 467:
```python
interaction = (en_diff ** 2) * (counts.get(e1, 1) * counts.get(e2, 1))
```

---

## 7. Physical Constants (Hardcoded Values)

| Constant | Symbol | Value | File | Line |
|----------|--------|-------|------|------|
| Boltzmann constant | $k_B$ | `8.617333262145e-5` eV/K | `obliex_model_comparison_cpu.py` | 136 |
| Boltzmann constant | $k_B$ | `8.617333262145e-5` eV/K | `inference_final.py` | 39 |
| Ea lower bound | — | `0.005` eV | `obliex_model_comparison_cpu.py` | 343 |
| Ea upper bound | — | `5.0` eV | `obliex_model_comparison_cpu.py` | 343 |
| Random seed | — | `42` | `inference_final.py` | 37 |
| Eval split fraction | — | `0.15` (15%) | `inference_final.py` | 115 |
| Fine-tune split | — | `0.40` remaining after eval | `inference_final.py` | 118 |
| Val/Test split | — | `0.50` of fine-tune remainder | `inference_final.py` | 119 |
| matminer M3GNet cutoff | — | `5.0` Å | `obliex_model_comparison_cpu.py` | 179 |
