# ⚠️ IonCast Error Report — Failure Modes & Edge Case Documentation

This document catalogs all documented failure modes, error-handling behaviors, and edge cases in the IonCast pipeline, traced to actual source code.

---

## Error Category 1: CIF Parsing Failures

### Source: `obliex_model_comparison_cpu.py`, lines 231–290

### Error 1.1: CIF File Not Found

**Trigger**: `mat_id` provided but `cif_dir / f"{mat_id}.cif"` does not exist  
**Handler**: `raise FileNotFoundError(f"CIF not found: {cif_path}")` (line 238)  
**Consequence**: Material is counted in `n_bad` counter; processing continues for remaining materials  
**Data loss**: Material is silently excluded from feature matrix  
**Code**:
```python
cif_path = cif_dir / f"{mat_id}.cif"
if not cif_path.exists():
    raise FileNotFoundError(f"CIF not found: {cif_path}")
```

---

### Error 1.2: Individual Featurizer Failure

**Trigger**: Any featurizer (Stoichiometry, ElementProperty, DensityFeatures, etc.) raises any exception  
**Handler**: `except Exception: pass` — silent failure for each featurizer block (lines 246–265)  
**Consequence**: Missing features for that featurizer group; remaining groups still run  
**Code pattern**:
```python
try:
    vals = stoich_f.featurize(comp)
    feats.update({...})
except Exception: pass   # Silently skips this feature group
```

> [!WARNING]
> **Silent Failure Risk**: The `except Exception: pass` pattern means a material can enter the feature matrix with **partial features** (missing a featurizer group) without any warning. This can cause systematic bias if certain material types consistently fail one featurizer.

---

### Error 1.3: Complete Feature Extraction Failure

**Trigger**: Any unhandled exception in `extract_features_for_id()` including CIF not found  
**Handler**: `except Exception: n_bad += 1` (lines 287–289)  
**Consequence**: Material is entirely excluded from feature matrix; `n_bad` incremented  
**Reporting**: Final count of `n_bad` printed: `"n_ok success / n_bad failed"` (line 291)  
**Code**:
```python
try:
    feat_dict[mat_id] = extract_features_for_id(...)
    n_ok += 1
except Exception:
    n_bad += 1
```

---

## Error Category 2: Data Loading Failures

### Error 2.1: Obliex.csv Not Found

**Trigger**: `OBLIEX_CSV` path does not exist  
**Handler**: `raise FileNotFoundError(...)` with explicit instruction message (lines 150–154)  
**Consequence**: Script exits immediately; no predictions produced  
**Code**:
```python
if not OBLIEX_CSV.exists():
    raise FileNotFoundError(
        f"❌  Cannot find '{OBLIEX_CSV}'.\n"
        "    Place Obliex.csv in Ionic_Conductivity_Pipeline/data/"
    )
```

---

### Error 2.2: Model File Not Found

**Trigger**: Any of the 5 required model `.pkl` files is missing  
**Handler**: Lists all missing files and raises `FileNotFoundError` (lines 304–312) or `sys.exit(1)` (inference_final.py line 178)  
**Code**:
```python
missing = [p for p in [MODEL1_META, MODEL1_BASE, MODEL1_MLP, MODEL1_QT, MODEL2_FILE] if not p.exists()]
if missing:
    raise FileNotFoundError("❌  Missing model files:\n" + ...)
```

---

## Error Category 3: M3GNet Embedding Failures

### Error 3.1: M3GNet Library Unavailable

**Trigger**: `matgl` or `dgl` package not installed  
**Handler**: `except Exception as exc: print(f"⚠️  M3GNet unavailable ({exc})")` (lines 209–212)  
**Fallback**: `return None, False` — `use_m3g = False`  
**Consequence**: All materials get `np.zeros(64)` instead of real GNN embedding (line 192)  
**Code**:
```python
except Exception as exc:
    print(f"⚠️  M3GNet unavailable ({exc}).")
    print("   Falling back to composition-only features (no graph embeddings).")
    return None, False
```

---

### Error 3.2: Single Material M3GNet Embedding Failure

**Trigger**: M3GNet loaded but fails on specific material (structure incompatibility, memory)  
**Handler**: `except Exception: return np.zeros(64)` (line 192–193)  
**Consequence**: That material gets zero M3GNet embedding silently  
**Code**:
```python
except Exception:
    return np.zeros(64)
```

---

## Error Category 4: Model Inference Failures

### Error 4.1: Base Model Prediction Failure

**Trigger**: Individual base model fails during `predict(X_343_norm)` call  
**Handler**: `except: base_preds[:, idx] = 0` (inference_final.py line 211)  
**Consequence**: Failed model contributes zeros to the ensemble; meta-regressor still runs  
**Code**:
```python
try:
    base_preds[:, idx] = m.predict(X_343_norm)
except:
    base_preds[:, idx] = 0
```

---

### Error 4.2: QuantileTransformer Failure

**Trigger**: `model1_qt.transform(X_343_norm)` fails  
**Handler**: `except: X_qt = np.random.randn(n, 343) * 0.1` (inference_final.py lines 214–217)  
**Consequence**: MLP models receive random noise instead of transformed features; MLP predictions will be meaningless  

> [!CAUTION]
> **High Impact Failure**: If QuantileTransformer fails, the MLP sub-models operate on random noise. This produces valid-looking but physically meaningless MLP predictions that contaminate the ensemble. This fallback should be replaced with an explicit error.

---

### Error 4.3: Model 2 LightGBM Failure

**Trigger**: `model2_lgb.predict(X_312_norm)` fails  
**Handler**: `except: log10_a = np.ones(n) * 2.0` (inference_final.py lines 231–233)  
**Consequence**: All samples receive `log10(A) = 2.0` → `A = 100 S·K/cm` (the old constant-A baseline)  
**Code**:
```python
try:
    log10_a = model2_lgb.predict(X_312_norm).flatten()
except:
    log10_a = np.ones(n) * 2.0
```

---

## Error Category 5: Physics Calculation Failures

### Error 5.1: Numerical Overflow/Underflow in Arrhenius

**Trigger**: Very high Ea or very low T → `exp(-Ea/kBT)` → 0 or overflow  
**Handler**: `try/except: sigma_T = np.nan` (obliex_model_comparison_cpu.py line 379)  
**Consequence**: That T-point returns NaN; other temperature points continue  
**Code**:
```python
try:
    log10_sig = log10_A_i - np.log10(T) - Ea_i / (np.log(10) * KB * T)
    sigma_T   = 10.0 ** log10_sig
except: sigma_T = np.nan
```

---

### Error 5.2: Division by Zero in Error Metrics

**Trigger**: `true_cond == 0` or `sigma_T == 0` in log-error calculation  
**Handler**: Explicit `if true_cond > 0 and np.isfinite(sigma_T) and sigma_T > 0` guard (line 383)  
**Consequence**: Material receives `best_err = inf`, `best_sigma = None`, `best_T = None`  

---

## Error Category 6: Formula Parsing Failures (SSEFeatureExtractor)

### Error 6.1: Unknown Element in Formula

**Trigger**: Formula contains element not in `ElementalDatabase` (covers only 30 elements)  
**Handler**: `return self.data[element].get(prop, 0)` with `if element in self.data` else `return 0`  
**Consequence**: Unknown element returns 0 for all elemental properties → systematic underestimation  
**Affected elements**: All elements not in the 30-element database (most lanthanides, actinides, Nb, Mo, W, etc.)

---

## Summary Table

| Error | Category | Impact | Handler | Visible to User? |
|-------|----------|--------|---------|-----------------|
| CIF not found | Parsing | Material excluded | `n_bad++` | ⚠️ Counter only |
| Featurizer failure | Parsing | Partial features | Silent `pass` | ❌ No |
| Full extraction failure | Parsing | Material excluded | `n_bad++` | ⚠️ Counter only |
| Missing CSV | Data loading | Script exit | Exception + message | ✅ Yes |
| Missing model files | Model loading | Script exit | Exception + list | ✅ Yes |
| M3GNet unavailable | Embedding | Zero embedding | Warning message | ✅ Yes |
| M3GNet per-material fail | Embedding | Zero embedding for material | Silent fallback | ❌ No |
| Base model fail | Inference | Zero contribution | `= 0` | ❌ No |
| QuantileTransformer fail | Inference | Random MLP inputs | Random noise | ❌ No |
| Model 2 fail | Inference | A defaults to 100 | `log10_a = 2.0` | ❌ No |
| Arrhenius overflow | Physics | NaN at T-point | `= np.nan` | ❌ No |
| Unknown element | Feature | Zero elemental props | 0-valued features | ❌ No |
