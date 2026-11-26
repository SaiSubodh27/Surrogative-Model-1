# 📤 IonCast Result Dictionary — Final Output Metric Definitions

Every predicted or computed output column is defined here with its physical meaning, formula, units, and code source.

---

## 1. Primary Model Outputs

### `pred_Ea` — Predicted Activation Energy

| Field | Value |
|-------|-------|
| **Definition** | Energy barrier [eV] for alkali (Li⁺) ion hopping between adjacent lattice sites |
| **Unit** | eV (electron-volt) |
| **Physical range** | 0.005 – 5.0 eV (enforced by `np.clip`) |
| **Typical good SSE** | < 0.4 eV |
| **Formula** | `Ea = clip(expm1(meta_output) / 10, 0.005, 5.0)` |
| **Code file** | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` |
| **Code lines** | 342–343 |
| **Produced by** | Model 1: Stacked Ensemble + Ridge Meta (`v5_meta_model.pkl`) |

```python
# Verified from obliex_model_comparison_cpu.py lines 342-343:
log_pred     = meta.predict(full_base)
barrier_pred = np.clip((np.expm1(log_pred)) / 10, 0.005, 5.0)
```

---

### `pred_log_A` / `log10_A` — Predicted Log10 Pre-exponential Factor

| Field | Value |
|-------|-------|
| **Definition** | log₁₀ of the Arrhenius pre-exponential factor A |
| **Unit** | Dimensionless (log₁₀ of S·K/cm) |
| **Physical meaning** | Entropy-weighted attempt frequency × geometry factor |
| **Formula** | Direct LightGBM regression output |
| **Code file** | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` |
| **Code lines** | 345–347 |
| **Produced by** | Model 2: LightGBM (`v5_model2_A.pkl`) |

```python
# Verified from obliex_model_comparison_cpu.py lines 345-347:
expected_312 = model_A.feature_name_
X_312        = X_all.reindex(columns=expected_312, fill_value=0)
log10_A_pred = model_A.predict(X_312)
```

---

### `A_pred` — Pre-exponential Factor (Linear Scale)

| Field | Value |
|-------|-------|
| **Definition** | `A = 10^log10_A` in linear S·K/cm units |
| **Unit** | S·K/cm |
| **Formula** | `A = 10^(log10_A_pred)` |
| **Code file** | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` |
| **Code lines** | 398 |

```python
# Verified from obliex_model_comparison_cpu.py line 398:
"A_pred": round(10 ** log10_A_i, 4),
```

---

## 2. Arrhenius Physics Outputs

### `sigma_T` — Ionic Conductivity at Temperature T

| Field | Value |
|-------|-------|
| **Definition** | Temperature-dependent ionic conductivity |
| **Unit** | S/cm |
| **Formula** | `σ(T) = (A / T) · exp(-Ea / (kB · T))` |
| **Equivalent log form** | `log10(σ) = log10(A) - log10(T) - Ea / (ln10 · kB · T)` |
| **kB constant** | `8.617333262145e-5` eV/K |
| **Code file** | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` |
| **Code lines** | 138–144, 376–378 |

```python
# Verified from obliex_model_comparison_cpu.py line 376-378:
log10_sig = log10_A_i - np.log10(T) - Ea_i / (np.log(10) * KB * T)
sigma_T   = 10.0 ** log10_sig
```

---

### `Sigma_300K` — Conductivity at 300K (Room Temperature)

| Field | Value |
|-------|-------|
| **Definition** | Predicted ionic conductivity at 300 K (room temperature) |
| **Unit** | S/cm |
| **Physical target** | > 1×10⁻³ S/cm for battery-grade SSE |
| **Code file** | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` |
| **Code lines** | 391 |

---

### `Sigma_600K` — Conductivity at 600K (High Temperature)

| Field | Value |
|-------|-------|
| **Definition** | Predicted ionic conductivity at 600 K |
| **Unit** | S/cm |
| **Interpretation** | High-temperature performance metric; relevant for solid oxide electrolytes |
| **Code lines** | 392 |

---

### `New_Pred_BestT` — Conductivity at Best-Match Temperature

| Field | Value |
|-------|-------|
| **Definition** | σ at the temperature T* that minimizes `|log10(σ_pred) - log10(σ_true)|` |
| **Unit** | S/cm |
| **Purpose** | Nearest-match evaluation metric for model performance |
| **Code file** | `10_benchmarks/cpu/obliex_model_comparison_cpu.py` |
| **Code lines** | 383–388 |

---

### `Best_Temp_K` — Best-Match Temperature

| Field | Value |
|-------|-------|
| **Definition** | Temperature T* ∈ {300, 325, ..., 750} K where prediction error is minimized |
| **Unit** | K |
| **Range** | 300 to 750 K (19 values, step 25 K) |

---

## 3. Error Metrics

### `New_LogError_BestT` — Log-scale Prediction Error

| Field | Value |
|-------|-------|
| **Definition** | `|log10(σ_pred@bestT) - log10(σ_true)|` |
| **Unit** | Dimensionless (orders of magnitude) |
| **Target** | < 1.0 (within 1 order of magnitude) |
| **Code lines** | 384, 402 |

---

### `Old_LogError` — Baseline Model Error

| Field | Value |
|-------|-------|
| **Definition** | `|log10(σ_old_pred) - log10(σ_true)|` for the constant-A baseline model |
| **Unit** | Dimensionless |
| **Baseline model** | Fixed A=100, fixed T (constant assumption) |

---

## 4. Candidate Ranking Metrics

> [!WARNING]
> The following ranking metric formulas are documented in `REPRODUCIBILITY.md` and `DATA_DICTIONARY.md` but the **executable Python implementation was NOT found** in available project source files. The formulas are reproduced from documentation.

### `HES_score` — High Energy Stability

| Field | Value |
|-------|-------|
| **Definition** | Stability composite: formation energy normalized by hull distance × mechanical stability |
| **Formula** | `HES = (E_formation / E_hull) × (K / G)` — NOT VERIFIED FROM AVAILABLE PROJECT FILES |
| **Unit** | Dimensionless |
| **Higher = better** | Yes (more stable) |

---

### `DRF_score` — Diffusion Rate Factor

| Field | Value |
|-------|-------|
| **Definition** | Boltzmann probability of ion hopping at 300K |
| **Formula** | `DRF = exp(-Ea / (kB × 300))` — NOT VERIFIED FROM AVAILABLE PROJECT FILES |
| **Unit** | Dimensionless (probability-like) |
| **Higher = better** | Yes (lower Ea → higher DRF) |

---

### `TEF_score` — Transport Efficiency Factor

| Field | Value |
|-------|-------|
| **Definition** | Ionic conductivity normalized by electronic leakage proxy |
| **Formula** | `TEF = σ_300K / (1 + electronic_conductivity_proxy)` — NOT VERIFIED FROM AVAILABLE PROJECT FILES |
| **Unit** | S/cm (effective) |
| **Note** | `TEF_raw`, `TEF_gruneisen`, `TEF_einstein_proxy` appear as model input features in `selected_features.json` |

---

### `TFI_rank` — Transport Figure of Merit

| Field | Value |
|-------|-------|
| **Definition** | Weighted composite of HES, DRF, TEF for overall candidate ranking |
| **Formula** | `TFI = 0.4 × log10(σ_300K) + 0.3 × (1/Ea) + 0.3 × HES` — NOT VERIFIED FROM AVAILABLE PROJECT FILES |
| **Unit** | Dimensionless composite score |
| **Higher = better** | Yes (better transport figure) |

---

## 5. Output File Locations

| Output | File Path | Format |
|--------|-----------|--------|
| Per-material Obliex results | `08_predictions/final_results/obliex_v6_final_predictions.csv` | CSV |
| CPU benchmark results | `10_benchmarks/cpu/outputs/obliex_results_cpu.csv` (generated) | CSV |
| Feature matrix | `04_feature_reduction/final_features/model_features.csv` | CSV |
| Selected v6 features | `04_feature_reduction/final_features/selected_features_v6.json` | JSON |
