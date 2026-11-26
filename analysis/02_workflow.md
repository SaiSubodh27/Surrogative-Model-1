# Phase 2: End-to-End Workflow Documentation

This section provides a rigorous, master's-level walkthrough of the **IonCast** prediction pipeline.

## 1. Data Ingestion & Sanitization
The pipeline begins by ingesting structural information, primarily from CIF (Crystallographic Information File) formats. 
- **Parsing**: `pymatgen` is used to load and sanitize the crystal structures.
- **Sanitization**: Structures are standardized (e.g. primitive cell reduction, oxidation state decoration if required). 

## 2. Featurization (The 343-Dimensional Manifold)
The core of the representation relies on generating physically invariant descriptors.
- **Compositional Descriptors**: Utilizing elemental statistics (Magpie) for means, variances, max, and min of elemental properties.
- **Structural Descriptors**: Using geometric and topological metrics (Voronoi polyhedra, packing fractions, bond lengths, unit cell parameters).
- **Output**: A 343-dimensional vector for each material.

## 3. Imputation and Scaling
- **Imputation**: Missing values are imputed using the **median** of the training distribution. Features with excessive missingness (>20%) flag the material as `PROVISIONAL`.
- **Scaling**: A custom `QuantileTransformer` maps the heavily skewed physical features (like volume or density) into a stable Gaussian $\mathcal{N}(0, 1)$ distribution. This is critical for stabilizing the Neural Network base learners.

## 4. Level-0 Base Learners (Heterogeneous Ensemble)
The transformed data is fed into an ensemble of diverse base learners:
- **Tree-based Models**: LightGBM, XGBoost, CatBoost, HistGradientBoosting, ExtraTrees.
- **Neural Networks**: MLP-1 (512-256-128-64 ReLU) and MLP-2 (256-256-256 Tanh).

## 5. Level-1 Meta-Model (Stacking)
- **Aggregation**: A `RidgeCV` meta-model combines the predictions from the 7 base learners.
- **Output**: The intrinsic **Activation Energy ($E_a$)** in eV.

## 6. Prefactor Model (A)
- A separate LightGBM model estimates the vibrational prefactor $\log_{10}(A)$.
- *Note on limitation*: Many simulation-output columns required for highly accurate prefactor estimates are unavailable directly from CIFs.

## 7. Experimental Domain Adaptation ($v6$ Corrector)
- **The Gap**: Ideal DFT structures vs. sintered ceramic pellets (grain boundaries, tortuosity).
- **Delta-Learning**: The $v6$ LightGBM corrector takes the structural/compositional features and the base model's predictions to predict the **experimental baseline conductivity** across 321 OBLiEx real solid-state electrolytes.

## 8. Final Arrhenius Prediction
The fully calibrated predictions for $E_a$ and $\log_{10}(A)$ are swept across temperature ($T$) using the Arrhenius relation to output $\sigma(T)$.
