"""
Script to generate and execute the complete, standalone IonCast Master Walkthrough Notebook
(IonCast_Master_Walkthrough.ipynb).
"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from pathlib import Path
import json

nb = new_notebook()
cells = []

# ==============================================================================
# CELL 0: TITLE & HERO BANNER
# ==============================================================================
cells.append(new_markdown_cell("""# ⚡ IonCast: End-to-End Solid-State Ionic Conductivity Prediction Pipeline
### *Physics-Constrained Heterogeneous Stacking Ensemble & Experimental Domain Adaptation ($v5 \longrightarrow v6$)*

---

## 🎯 Executive Overview & What We Faced Till Now

Solid-state lithium batteries require electrolyte materials with **high ionic conductivity ($\sigma \ge 10^{-3}\text{ S/cm}$)** and **low activation barriers ($E_a \le 0.35\text{ eV}$)**. In this project, we developed the **IonCast** surrogate modeling pipeline.

### The 3 Core Challenges We Solved:
1. **The Physics Decoupling Challenge**: 
   - Directly predicting ionic conductivity $\sigma$ as a single black box fails across varying temperatures.
   - We decoupled prediction into intrinsic **Activation Energy ($E_a$)** and vibrational **Prefactor ($A$)** via the Arrhenius equation:
     $$\log_{10}\sigma(T) = \log_{10}A - \frac{E_a}{k_B T \ln 10}$$
2. **The High-Dimensional Feature Space (343 Descriptors) & Scale Imbalance**:
   - Physical descriptors span huge numerical disparities (e.g. Volume $= 1059\text{ \AA}^3$ vs. Li fraction $= 0.15$).
   - We engineered a **500-Quantile Transformer with Gaussian Probit Mapping ($\mathcal{N}(0, 1)$)** to enable Neural Networks (MLPs) to train stably alongside Decision Tree models.
3. **The Experimental Domain Gap (DFT vs. Real Sintered Pellets)**:
   - Raw $v5$ models trained on ideal single-crystal DFT overpredict conductivity on laboratory ceramic pellets due to **grain-boundary impedance** ($R^2 = -1.33$ on 321 real OBLiEx electrolytes).
   - We designed the **$v6$ $\Delta$-Learning Corrector**, boosting experimental accuracy to **$R^2 = +0.9387$** ($\text{MAE} = 0.484\text{ orders of magnitude}$).

---

### 🗺️ Master Pipeline Architecture
```
[Input: Crystal CIF / Formula]
              │
              ▼
[Stage 1: Feature Extraction] ──► 343 Invariant Descriptors (Magpie + Geometry + Elasticity)
              │
              ├───────────────────────────────────┐
              ▼ (Raw Features)                    ▼ (Quantile Transformed: N(0, 1))
[Stage 2: Level-0 Base Learners]          [Stage 2b: Neural Networks]
  • LightGBM                                • MLP-1 (512-256-128-64 ReLU)
  • XGBoost                                 • MLP-2 (256-256-256 Tanh)
  • CatBoost                                      │
  • HistGradientBoosting                          │
  • ExtraTrees                                    │
              │                                   │
              └─────────────────┬─────────────────┘
                                │ 7 Model Predictions
                                ▼
[Stage 3: Level-1 Stacking] ──► RidgeCV Meta-Model ──► Intrinsic Activation Energy E_a (eV)
                                │
[Stage 4: Prefactor Model A]──► LightGBM Regressor  ──► Vibrational Prefactor log10(A)
                                │
[Stage 5: v6 Delta Corrector]─► LightGBM on 321 OBLiEx Pellets ──► Experimental Baseline (298.15 K)
                                │
                                ▼
[Stage 6: Arrhenius Sweep]  ──► Calibrated Conductivity σ(T) from -20°C to 100°C
```
"""))

# ==============================================================================
# CELL 1: SETUP & ENVIRONMENT
# ==============================================================================
cells.append(new_code_cell("""# Setup, imports, and cross-version compatibility bridge
import os
import sys
import math
import warnings
from pathlib import Path

# Silence non-critical warnings
warnings.filterwarnings('ignore')
os.environ["PYTHONWARNINGS"] = "ignore"

# Cross-version unpickling compatibility bridge for scikit-learn
try:
    import sklearn._loss
    sys.modules.setdefault('_loss', sklearn._loss)
    for sub in ['loss', '_loss', 'link', 'distribution']:
        if hasattr(sklearn._loss, sub):
            sys.modules.setdefault(f'_loss.{sub}', getattr(sklearn._loss, sub))
except Exception:
    pass

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Matplotlib formatting for publication-quality figures
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# Paths configuration
MODELS_DIR = Path("final_models/pretrained_models")
if not MODELS_DIR.exists():
    MODELS_DIR = Path("Surrogate_models_Colab_Package/final_models/pretrained_models")

DATASETS_DIR = Path("datasets")
if not DATASETS_DIR.exists():
    DATASETS_DIR = Path("Surrogate_models_Colab_Package/datasets")

print(f"✅ Environment initialized.")
print(f"📁 Models Directory:   {MODELS_DIR.resolve()}")
print(f"📁 Datasets Directory: {DATASETS_DIR.resolve()}")
"""))

# ==============================================================================
# CELL 2: LOAD & INSPECT 343 DESCRIPTOR DATASET
# ==============================================================================
cells.append(new_markdown_cell("""## 📦 Stage 1: The 343 Descriptor Feature Space & Extraction

We engineered **343 invariant physical, chemical, and topological descriptors** divided into 3 major families:
1. **Compositional Statistics (Magpie)**: Mean, variance, and extrema of electronegativities, covalent radii, valence states, and melting temperatures.
2. **Crystallographic Local Geometry**: Voronoi face areas, Li-anion bond lengths, coordination numbers, Wyckoff site multiplicities, and 1D/2D/3D percolation networks.
3. **Continuum Mechanical & Thermodynamic**: Bulk modulus ($K$), Shear modulus ($G$), Young's modulus ($E$), Poisson ratio, Debye acoustic velocity, and energy above hull.

Let's load the dataset and inspect a concrete material sample!
"""))

cells.append(new_code_cell("""# Load the 343 Ordered Descriptors Dataset
dataset_path = DATASETS_DIR / "v5_343_descriptors_ordered.csv"
if not dataset_path.exists():
    dataset_path = DATASETS_DIR / "v5_merged_training_dataset.csv"

df = pd.read_csv(dataset_path)
print(f"✅ Loaded 343-Descriptor Dataset: {df.shape[0]} materials × {df.shape[1]} columns")

# Separate metadata and descriptor columns
meta_cols = [c for c in ['material_id', 'formula_pretty'] if c in df.columns]
feature_cols = [c for c in df.columns if c not in meta_cols]
print(f"📊 Number of Active Feature Descriptors: {len(feature_cols)}")

# Pick a representative candidate material for our deep walkthrough
sample_idx = 0
sample_row = df.iloc[sample_idx]
sample_id = sample_row.get('material_id', f'Material-{sample_idx}')
sample_formula = sample_row.get('formula_pretty', 'Li-Electrolyte')

print(f"\\n🔬 Selected Walkthrough Material: {sample_formula} ({sample_id})")

# Categorize and display key extracted features
demo_summary = {
    "Thermodynamic & Mechanical": ["volume", "density", "band_gap", "K_GPa", "G_GPa", "energy_above_hull"],
    "Composition & Valence": ["comp_form_li_fraction", "magpie_MagpieData_mean_Electronegativity", "magpie_MagpieData_mean_MeltingT"],
    "Crystallographic Geometry": ["cif_v3_c3_li_anion_bl_mu", "cif_v3_c3_bottleneck_min", "cif_v3_c3_voro_face_mu"]
}

print("=" * 85)
print(f"{'Category':<28} | {'Feature Name':<38} | {'Extracted Value':<12}")
print("=" * 85)
for cat, feats in demo_summary.items():
    for f in feats:
        if f in df.columns:
            val = float(sample_row[f])
            print(f"{cat:<28} | {f:<38} | {val:<12.4f}")
print("=" * 85)
"""))

# ==============================================================================
# CELL 3: QUANTILE TRANSFORMER DEEP DIVE
# ==============================================================================
cells.append(new_markdown_cell("""## 🔄 Stage 2: Quantile Transformation ($x \longrightarrow u \longrightarrow z$)

### Why MLPs Need This:
In the raw feature space, `volume` spans up to $1,059\text{ \AA}^3$ while `li_fraction` is $0.15$. Unscaled inputs cause gradient explosion in neural networks.

### The 2-Stage Mathematics:
1. **Stage 1 (Empirical CDF Mapping)**:
   Maps raw $x$ to uniform percentile rank $u \in [0, 1]$ via piecewise linear interpolation over 500 quantiles:
   $$u = \hat{F}(x) = p_k + \frac{x - q_k}{q_{k+1} - q_k}(p_{k+1} - p_k)$$
2. **Stage 2 (Probit / Inverse Gaussian Mapping)**:
   Maps uniform percentile $u$ into standard Gaussian $\mathcal{N}(0, 1)$ via the Probit function:
   $$z = \Phi^{-1}(u) = \sqrt{2} \cdot \text{erf}^{-1}(2u - 1)$$

Let's run the real transformer and visualize the transformation!
"""))

cells.append(new_code_cell("""# Load QuantileTransformer
qt = joblib.load(MODELS_DIR / "v5_quantile_transformer.pkl")
exact_qt_cols = list(qt.feature_names_in_)

# Extract features for our sample
raw_vector = df[exact_qt_cols].iloc[[sample_idx]]
gaussian_vector = qt.transform(raw_vector)[0]

# Compute percentiles u and compare side-by-side with raw features
print(f"=== QUANTILE TRANSFORMATION OF {sample_formula} ({sample_id}) ===")
print("=" * 95)
print(f"| {'Feature Name':<35} | {'Raw Value':<15} | {'Percentile (u)':<16} | {'Fed to MLP (z-score)':<20} |")
print("=" * 95)

demo_display = ['volume', 'band_gap', 'density', 'K_GPa', 'G_GPa', 'comp_form_li_fraction', 'cif_v3_c3_li_anion_bl_mu']
for f in demo_display:
    if f in exact_qt_cols:
        idx = exact_qt_cols.index(f)
        raw_v = float(raw_vector[f].values[0])
        z_v = float(gaussian_vector[idx])
        u_v = 0.5 * (1.0 + math.erf(z_v / math.sqrt(2.0)))
        print(f"| {f:<35} | {raw_v:<15.4f} | {u_v*100:<15.1f}% | {z_v:<+20.4f} |")
print("=" * 95)

# Visual Comparison Plot: Raw Skewed Volume vs Transformed Gaussian z-score
all_raw_vol = df['volume'].values
all_trans = qt.transform(df[exact_qt_cols])
vol_idx = exact_qt_cols.index('volume')
all_z_vol = all_trans[:, vol_idx]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(all_raw_vol, bins=40, color='#3498db', edgecolor='black', alpha=0.8)
axes[0].set_title('BEFORE: Raw Unit Cell Volume (Skewed Distribution)')
axes[0].set_xlabel('Volume (Å³)')
axes[0].set_ylabel('Material Count')

axes[1].hist(all_z_vol, bins=40, color='#2ecc71', edgecolor='black', alpha=0.8)
axes[1].axvline(0, color='red', linestyle='--', label='Mean (μ=0)')
axes[1].set_title('AFTER: Quantile-Transformed Volume (Standard Gaussian N(0,1))')
axes[1].set_xlabel('Normalized z-score')
axes[1].set_ylabel('Material Count')
axes[1].legend()

plt.tight_layout()
plt.show()
"""))

# ==============================================================================
# CELL 4: LEVEL-0 BASE MODELS & MLPS
# ==============================================================================
cells.append(new_markdown_cell("""## 🌲 Stage 3: Level-0 Heterogeneous Base Learners (5 Trees + 2 MLPs)

We evaluate our 343 features through a **heterogeneous Level-0 ensemble**:
- **5 Tree Models (Raw Features)**:
  1. `LightGBM` (Leaf-wise gradient boosting)
  2. `XGBoost` (2nd-order Hessian regularized trees)
  3. `CatBoost` (Symmetric oblivious trees)
  4. `HistGradientBoosting` (Histogram binning)
  5. `ExtraTrees` (Extremely randomized forest)
- **2 MLP Neural Networks (Gaussian Transformed Features)**:
  6. `MLP-1` (512-256-128-64 deep network with ReLU activation)
  7. `MLP-2` (256-256-256 network with Tanh activation)

Let's execute all 7 models on our material, inspect individual predictions, and identify the **Highest Score**, **Least Score**, and **Ensemble Uncertainty**!
"""))

cells.append(new_code_cell("""# Load Tree Base Models and MLP Models
base_models = joblib.load(MODELS_DIR / "v5_base_models.pkl")
mlp_models = joblib.load(MODELS_DIR / "v5_mlp_models.pkl")

# Collect 7 Level-0 Predictions
predictions_log_space = {}
predictions_ea_ev = {}

# 1. Evaluate 5 Tree Models on Raw Features
for name, model in base_models.items():
    pred_log = float(model.predict(raw_vector.values)[0])
    pred_ev = float(np.clip(np.expm1(pred_log) / 10.0, 0.005, 5.0))
    predictions_log_space[f"Tree_{name}"] = pred_log
    predictions_ea_ev[f"Tree_{name}"] = pred_ev

# 2. Evaluate 2 MLPs on Quantile Transformed Features
for name, model in mlp_models.items():
    pred_log = float(model.predict(gaussian_vector.reshape(1, -1))[0])
    pred_ev = float(np.clip(np.expm1(pred_log) / 10.0, 0.005, 5.0))
    predictions_log_space[f"MLP_{name}"] = pred_log
    predictions_ea_ev[f"MLP_{name}"] = pred_ev

# Display Model Breakdown Table
print(f"=== LEVEL-0 BASE MODEL PREDICTIONS FOR {sample_formula} ===")
print("=" * 70)
print(f"| {'Model Type':<15} | {'Architecture':<20} | {'Predicted Ea (eV)':<25} |")
print("=" * 70)
for m_name, ea_val in predictions_ea_ev.items():
    m_type = "Decision Tree" if "Tree" in m_name else "Neural Network"
    print(f"| {m_type:<15} | {m_name:<20} | {ea_val:<25.4f} |")
print("=" * 70)

# Statistical Analysis: Highest, Least, Mean, Spread
ea_array = np.array(list(predictions_ea_ev.values()))
highest_model = max(predictions_ea_ev, key=predictions_ea_ev.get)
least_model = min(predictions_ea_ev, key=predictions_ea_ev.get)

print(f"\\n📈 Highest Predicted Ea: {predictions_ea_ev[highest_model]:.4f} eV ({highest_model})")
print(f"📉 Least Predicted Ea:   {predictions_ea_ev[least_model]:.4f} eV ({least_model})")
print(f"📊 Ensemble Mean Ea:     {np.mean(ea_array):.4f} eV")
print(f"🎯 Model Uncertainty (σ): ±{np.std(ea_array):.4f} eV (High confidence if σ < 0.08 eV)")
"""))

# ==============================================================================
# CELL 5: LEVEL-1 STACKING META-MODEL
# ==============================================================================
cells.append(new_markdown_cell("""## ⚖️ Stage 4: Level-1 Stacking Meta-Model (`v5_meta_model.pkl`)

Instead of taking a simple unweighted average, we use **Stacking Generalization (Wolpert, 1992)** with a **RidgeCV Meta-Learner**.

### The Mathematics:
$$\text{meta\_log\_pred} = w_0 + \sum_{i=1}^{7} w_i \cdot z_i$$
$$E_a\;(\text{eV}) = \frac{\exp(\text{meta\_log\_pred}) - 1}{10.0}$$

Ridge regression ($L_2$ regularization) solves multicollinearity among the 7 collinear base predictors and assigns mathematically optimal trust weights!
"""))

cells.append(new_code_cell("""# Load Meta-Model (RidgeCV)
meta_model = joblib.load(MODELS_DIR / "v5_meta_model.pkl")

# Assemble the 7-dimensional stacking vector
ensemble_input = np.array([list(predictions_log_space.values())])

# Execute Meta-Model
meta_log_pred = float(meta_model.predict(ensemble_input)[0])
final_Ea_eV = float(np.clip(np.expm1(meta_log_pred) / 10.0, 0.005, 5.0))

# Display Learned Stacking Weights
model_labels = ['LightGBM', 'XGBoost', 'CatBoost', 'HistGB', 'ExtraTrees', 'MLP-1', 'MLP-2']
weights = meta_model.coef_
intercept = meta_model.intercept_

print("=== LEARNED RIDGE META-MODEL WEIGHTS ===")
print("=" * 55)
print(f"{'Base Model':<20} | {'Assigned Weight (w_i)':<25}")
print("=" * 55)
for lbl, w in zip(model_labels, weights):
    print(f"{lbl:<20} | {w:+.5f}")
print("=" * 55)
print(f"{'Intercept (w_0)':<20} | {intercept:+.5f}")
print("=" * 55)

print(f"\\n🏆 FINAL INTRINSIC ACTIVATION ENERGY: E_a = {final_Ea_eV:.4f} eV")
"""))

# ==============================================================================
# CELL 6: MODEL 2 PREFACTOR A
# ==============================================================================
cells.append(new_markdown_cell("""## ⏱️ Stage 5: Model 2 (Vibrational Prefactor $\log_{10} A$)

In parallel with $E_a$, [`v5_model2_A.pkl`](file:///c:/Users/saisu/OneDrive/Desktop/Surroggative%20modesl/final_models/pretrained_models/v5_model2_A.pkl) predicts the vibrational prefactor $A$ based on Debye phonon velocities ($\nu_D \propto \sqrt{E/\rho}$), jump distances, and mobile ion densities:
$$A = 10^{\text{pred\_log10\_A}}$$
$$\sigma_{\text{base}}(298.15\text{ K}) = A \cdot \exp\left(-\frac{E_a}{k_B \cdot 298.15}\right)$$
"""))

cells.append(new_code_cell("""# Load Model 2 (Prefactor log10_A)
model_A = joblib.load(MODELS_DIR / "v5_model2_A.pkl")
cols_A = model_A.feature_name_ if hasattr(model_A, "feature_name_") else model_A.booster_.feature_name()

# Align features and predict log10(A)
feat_A = df[[c for c in cols_A if c in df.columns]].iloc[[sample_idx]]
pred_log10_A = float(model_A.predict(feat_A.values)[0])
A_prefactor = float(10 ** pred_log10_A)

K_B = 8.617333262145e-5
T_room = 298.15

# Calculate raw DFT Arrhenius conductivity
base_sigma = A_prefactor * math.exp(-final_Ea_eV / (K_B * T_room))
base_log_sigma = math.log10(base_sigma + 1e-25)

print(f"=== PREFACTOR & BASE DFT CONDUCTIVITY (ROOM TEMP) ===")
print(f"• Predicted log10(A):         {pred_log10_A:.4f}")
print(f"• Vibrational Prefactor (A):  {A_prefactor:.4e} S/cm")
print(f"• Intrinsic Activation Energy:{final_Ea_eV:.4f} eV")
print(f"• Base DFT Conductivity:      {base_sigma:.4e} S/cm (log10(σ) = {base_log_sigma:.3f})")
"""))

# ==============================================================================
# CELL 7: V6 DELTA-LEARNING CORRECTOR & OBLIEX
# ==============================================================================
cells.append(new_markdown_cell("""## 🔬 Stage 6: The Experimental Domain Gap & $v6$ Corrector

### The Microstructural Domain Gap:
DFT models evaluate single crystals without grain boundaries. But real synthesized ceramic electrolytes are **polycrystalline pellets** containing:
- **Grain boundary resistance ($R_{\text{gb}}$)**
- **Intergranular porosity and voids**
- **Microstructural tortuosity**

Raw $v5$ DFT models yield an $R^2 = -1.33$ on real experimental databases like OBLiEx.

### The $v6$ $\Delta$-Learning Solution:
We trained a LightGBM regressor on 321 synthesized OBLiEx electrolytes using **Residual / Delta Learning**:
$$\log_{10}\sigma_{\text{corrected}}(298.15\text{ K}) = -3.585 + \text{Predicted Residual } \Delta(\mathbf{x})$$

Let's inspect the $v6$ corrector, its top feature importances, and parity performance!
"""))

cells.append(new_code_cell("""# Load v6 Corrector and OBLiEx Benchmark Dataset
v6_corrector = joblib.load(MODELS_DIR / "v6_corrector_model.pkl")
obliex_df = pd.read_csv(DATASETS_DIR / "obliex_v6_final_predictions.csv")

# Extract top feature importances of the v6 Corrector
corrector_cols = v6_corrector.feature_name_ if hasattr(v6_corrector, 'feature_name_') else v6_corrector.booster_.feature_name()
importances = v6_corrector.feature_importances_
top_idx = np.argsort(importances)[::-1][:8]

print("=== TOP 8 FEATURE IMPORTANCES FOR v6 EXPERIMENTAL CORRECTOR ===")
print("=" * 65)
print(f"{'Rank':<6} | {'Feature Name':<38} | {'Importance Split':<15}")
print("=" * 65)
for rank, idx in enumerate(top_idx, 1):
    print(f"#{rank:<5} | {corrector_cols[idx]:<38} | {importances[idx]:<15}")
print("=" * 65)

# Calculate statistics on the 321 OBLiEx materials
y_true = obliex_df['log10_total_conductivity_true'].values
y_pred_v6 = obliex_df['log10_total_conductivity_v6_corrected'].values
y_pred_raw = obliex_df['log10_total_conductivity_v5_base'].values

from sklearn.metrics import r2_score, mean_absolute_error

r2_raw = r2_score(y_true, y_pred_raw)
mae_raw = mean_absolute_error(y_true, y_pred_raw)

r2_v6 = r2_score(y_true, y_pred_v6)
mae_v6 = mean_absolute_error(y_true, y_pred_v6)

print(f"\\n📊 OBLiEx Experimental Dataset Benchmark (N = {len(obliex_df)} electrolytes):")
print(f"  • Raw v5 DFT Model:    R² = {r2_raw:+.4f} | MAE = {mae_raw:.4f} orders of magnitude")
print(f"  • v6 Delta Corrector:  R² = {r2_v6:+.4f} | MAE = {mae_v6:.4f} orders of magnitude")

# Parity Plot: Before vs After Correction
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Plot 1: Before Correction (Raw DFT v5)
axes[0].scatter(y_true, y_pred_raw, color='#e74c3c', alpha=0.6, edgecolors='k', s=45)
axes[0].plot([-12, 0], [-12, 0], 'k--', lw=1.5, label='Ideal Parity (y = x)')
axes[0].set_title(f'BEFORE: Raw DFT v5 Model\\n(R² = {r2_raw:.2f}, MAE = {mae_raw:.2f} orders)', color='#c0392b', fontweight='bold')
axes[0].set_xlabel('Experimental log₁₀(σ) [S/cm]')
axes[0].set_ylabel('Predicted log₁₀(σ) [S/cm]')
axes[0].set_xlim(-12, 0)
axes[0].set_ylim(-12, 0)
axes[0].legend()

# Plot 2: After Correction (v6 Delta Learner)
axes[1].scatter(y_true, y_pred_v6, color='#27ae60', alpha=0.6, edgecolors='k', s=45)
axes[1].plot([-12, 0], [-12, 0], 'k--', lw=1.5, label='Ideal Parity (y = x)')
axes[1].set_title(f'AFTER: v6 Delta Corrector\\n(R² = +{r2_v6:.4f}, MAE = {mae_v6:.3f} orders)', color='#27ae60', fontweight='bold')
axes[1].set_xlabel('Experimental log₁₀(σ) [S/cm]')
axes[1].set_ylabel('Predicted log₁₀(σ) [S/cm]')
axes[1].set_xlim(-12, 0)
axes[1].set_ylim(-12, 0)
axes[1].legend()

plt.tight_layout()
plt.show()
"""))

# ==============================================================================
# CELL 8: TEMPERATURE SWEEPS & ARRHENIUS EXTRAPOLATION
# ==============================================================================
cells.append(new_markdown_cell("""## 🌡️ Stage 7: Unified Arrhenius Temperature Sweep

### Why We Still Retained $v5$:
The $v6$ corrector predicts room-temperature baseline $\log_{10}\sigma_{\text{corr}}(298.15\text{ K})$. 
To predict conductivity across real operating conditions ($-20^\circ\text{C}$ winter conditions up to $+100^\circ\text{C}$ fast charging), we **strictly require the Activation Energy $E_a$ from the $v5$ ensemble**:

$$\log_{10}\sigma(T) = \log_{10}\sigma(298.15\text{ K}) - \frac{E_a}{k_B \ln 10} \left(\frac{1}{T} - \frac{1}{298.15}\right)$$

Let's generate the complete temperature profile for our material!
"""))

cells.append(new_code_cell("""# Temperature Sweep from -20°C (253.15 K) to 100°C (373.15 K)
T_celsius = np.linspace(-20, 100, 50)
T_kelvin = T_celsius + 273.15

# Room temperature calibrated baseline for our sample
OBLIEX_ANCHOR = -3.5849667990023195
# Get corrector prediction for sample
corr_feats = df[[c for c in corrector_cols if c in df.columns]].iloc[[sample_idx]]
sample_residual = float(v6_corrector.predict(corr_feats.values)[0])
log_sigma_298 = OBLIEX_ANCHOR + sample_residual

# Analytical Arrhenius Shift via v5 Activation Energy
temp_shifts = -(final_Ea_eV / (K_B * math.log(10))) * ((1.0 / T_kelvin) - (1.0 / 298.15))
log_sigma_T = log_sigma_298 + temp_shifts
sigma_T = 10 ** log_sigma_T

# Plot Arrhenius Diagram (log10(σ) vs 1000/T) and Temperature Curve
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Plot 1: Arrhenius Plot
inv_T = 1000.0 / T_kelvin
axes[0].plot(inv_T, log_sigma_T, color='#8e44ad', lw=2.5, marker='o', markersize=3)
axes[0].axvline(1000.0 / 298.15, color='gray', linestyle=':', label='Room Temp (25°C)')
axes[0].set_title(f'Arrhenius Plot for {sample_formula}\\nSlope = -Ea / (kB · ln10) = -{final_Ea_eV:.2f} eV')
axes[0].set_xlabel('1000 / T (K⁻¹)')
axes[0].set_ylabel('log₁₀(σ) [S/cm]')
axes[0].legend()

# Plot 2: Conductivity vs Temperature in Celsius
axes[1].plot(T_celsius, log_sigma_T, color='#2980b9', lw=2.5)
axes[1].axhline(-3.0, color='red', linestyle='--', label='Commercial Target (1 mS/cm)')
axes[1].fill_between(T_celsius, -12, -3, color='gray', alpha=0.1)
axes[1].set_title(f'Conductivity vs. Operating Temperature (°C)')
axes[1].set_xlabel('Temperature (°C)')
axes[1].set_ylabel('log₁₀(σ) [S/cm]')
axes[1].set_ylim(min(log_sigma_T) - 1, max(log_sigma_T) + 1)
axes[1].legend()

plt.tight_layout()
plt.show()

print(f"=== TEMPERATURE PERFORMANCE SUMMARY FOR {sample_formula} ===")
print(f"• Cold Temp (-20°C / 253 K): σ = {10**log_sigma_T[0]:.3e} S/cm (log10 = {log_sigma_T[0]:.2f})")
print(f"• Room Temp (+25°C / 298 K): σ = {10**log_sigma_298:.3e} S/cm (log10 = {log_sigma_298:.2f})")
print(f"• High Temp (+80°C / 353 K): σ = {10**log_sigma_T[-9]:.3e} S/cm (log10 = {log_sigma_T[-9]:.2f})")
"""))

# ==============================================================================
# CELL 9: SUMMARY MATRIX FOR CODE REVIEW
# ==============================================================================
cells.append(new_markdown_cell("""## 📋 Executive Summary Table for Mentors & Reviewers

| Pipeline Component | Input Data / Features | Model Architecture | Mathematical Formula | Physical Role in IonCast |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1: Feature Extraction** | CIF / Crystal Structure | Matminer + Pymatgen | 343 Descriptors (Geometry, Magpie, Elastic) | Quantifies atomic topology, bonding, and lattice stiffness. |
| **Stage 2: Normalization** | 343 Raw Descriptors | `v5_quantile_transformer.pkl` | $u = \hat{F}(x), \quad z = \Phi^{-1}(u)$ | Converts skewed features to zero-mean Gaussian $\mathcal{N}(0, 1)$ for neural nets. |
| **Stage 3: Level-0 Base Learners** | 343 Features | 5 Trees + 2 MLPs (ReLU & Tanh) | GOSS, Hessian splits, ReLU/Tanh activations | Captures discrete structural boundaries and smooth energy landscapes. |
| **Stage 4: Level-1 Stacking** | 7 Model Predictions | `v5_meta_model.pkl` (RidgeCV) | $\mathbf{w}^* = (\mathbf{Z}^T\mathbf{Z} + \lambda\mathbf{I})^{-1}\mathbf{Z}^T\mathbf{y}$ | Solves multicollinearity to output optimal intrinsic Activation Energy $E_a$ ($\text{eV}$). |
| **Stage 5: Prefactor Model** | Geometry & Phonon Proxies | `v5_model2_A.pkl` (LightGBM) | $A = 10^{\text{pred}}$ | Predicts vibrational attempt frequency $\nu_0$ and hopping distance $d$. |
| **Stage 6: $\Delta$-Corrector** | 81 Compositional Features | `v6_corrector_model.pkl` (LightGBM) | $\Delta \log_{10}\sigma = \text{Target} - (-3.585)$ | Bridges the grain boundary impedance gap on real pellets ($R^2 = +0.9387$). |
| **Stage 7: Arrhenius Extrapolation** | $v6$ Baseline + $v5$ $E_a$ | Analytical Arrhenius Equation | $\log_{10}\sigma(T) = \log_{10}\sigma_{298} - \frac{E_a}{k_B \ln 10}(1/T - 1/298)$ | Enables accurate conductivity predictions at any EV operating temperature. |
"""))

nb['cells'] = cells

out_notebook_path = Path("notebook_models/IonCast_Master_Walkthrough.ipynb")
out_notebook_path.parent.mkdir(parents=True, exist_ok=True)
out_notebook_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

# Also save a copy at the workspace root for convenient 1-click access
root_notebook_path = Path("IonCast_Master_Walkthrough.ipynb")
root_notebook_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

print(f"[OK] Generated Master Notebook at: {out_notebook_path.resolve()}")
print(f"[OK] Generated Workspace Copy at:  {root_notebook_path.resolve()}")
