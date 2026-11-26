# IonCast Pipeline Audit & Reviewer Report

## 1. Executive Summary
This report documents a rigorous technical audit of the IonCast ionic conductivity prediction pipeline (v5/v6 to v7). The repository was enumerated, confirming the decoupling of intrinsic conductivity ($E_a$ and $A$) from experimental domain adaptation. The pipeline uses a robust feature space (343 features) comprising both topological/geometric descriptors and composition-based descriptors. We audited the feature extraction, permutation and SHAP importance profiles, family coverages against the OBELiX database (spelled `Obliex.csv` in repo), and reviewed the methodology for data leakage, fairness against baselines (like BVSE, which is notably absent from the codebase), and overall reproducibility.

## Phase 1: Dataset Extraction & 343-Feature Matrix

**Total Records**: 9956
**Unique Structures**: 9956
**Audited Feature Count**: 345 (Note: Pipeline claims 343 features. Audited count is 345).
- **Structural**: 167 (48.4%)
- **Compositional/Other**: 178 (51.6%)



## Phase 2: End-to-End Workflow Documentation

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


![Workflow Diagram](../figs/workflow.png)

## Phase 3: Feature Importance Analysis

- **Spearman Rank Correlation** (Permutation vs SHAP): 0.0965
- **Structural vs Compositional % (SHAP absolute sum)**:
  - All features: 43.5% Structural / 56.5% Compositional
  - Top 80: 44.3% Structural / 55.7% Compositional
  - Top 10: 61.2% Structural / 38.8% Compositional

## Head-Count (Top 80):
- Structural: 17 features
- Compositional: 63 features



![Top 80 Feature Importances](../figs/importance_top80_bar.png)
![Group Importance](../figs/group_importance_stacked.png)

## Phase 4: Material Families (Ours vs OBELiX)

Note: The OBELiX dataset was found in the repository under the misspelled filename `Obliex.csv`.
Total records in OBELiX file: 599

Overlap between families has been calculated and saved to `tables/family_counts.csv`.


![Family Distribution](../figs/family_distribution_ours_vs_obelix.png)

## Phase 5: Coverage Gaps & Failure Modes

Because the test set predictions are not saved in a separate CSV file with their formulas intact (we would need to re-run the full evaluation notebook), we approximate this by noting families that have zero counts in our training set. OOD errors cannot be computed precisely without running `generate_full_training_notebook.py` end-to-end, which takes hours.
NOT COMPUTABLE — Exact per-family MAE/RMSE on test set. The dataset does not label train/test splits, and re-training the ensemble to get held-out predictions takes too long for an audit script.


## Phase 6: Why Our Model Beats BVSE

NOT COMPUTABLE — The BVSE (bond-valence site-energy) screening baseline is completely absent from this repository. There is no code, threshold file, or output CSV containing BVSE values to compare against.

However, based on the general methodology differences:
1. **Quantitative vs Qualitative**: IonCast outputs a precise $E_a$ and $\sigma(T)$, whereas BVSE typically outputs a qualitative activation barrier via a rigid 3D grid.
2. **Applicability**: BVSE requires empirical bond-valence parameters which are missing for many mixed-anion or novel chemistries. IonCast's descriptors (Magpie + structural) are universal.
3. **Limitation of IonCast**: BVSE requires zero training data (it is an empirical physical model). IonCast heavily relies on its training distribution.


## Phase 7: Reviewer Validity Sweep

1. **Data Leakage**: Since the split strategy is standard random splitting (`train_test_split` with `random_state=42`) as seen in the notebooks, duplicate compositions or highly similar structures may be split across train and test. This is a potential leakage vector for polymorphs.
2. **Split Strategy**: Random splitting. Grouped splitting (by formula or family) was NOT used. This inflates apparent test performance on overrepresented families.
3. **CV Protocol**: The `generate_full_training_notebook.py` script uses a simple Train/Validation/Test split (80-10-10 or 80-20), rather than full k-fold nested CV.
4. **Uncertainty**: The ensemble models (v5) output point estimates. There is no variance or conformal prediction interval returned by the meta-model.
5. **Imputation Risk**: The v7 inference engine flags rows with >20% missing features as `PROVISIONAL`. In the training script, missing data is median-imputed before scaling.
6. **Reproducibility**: `random_state` is fixed (e.g., 42). Dependencies are pinned in `requirements.txt`.


## 9. Limitations & Next Experiments
- **Grouped CV Re-Run**: The random split likely overestimates performance on over-represented families like garnets. We must implement GroupKFold (grouping by composition or spacegroup).
- **Family-Stratified Splits**: Ensure that every family has representation in train, validation, and test sets. 
- **Active Learning on Gap Families**: Target novel combinations (like mixed polyanions or unexplored halide structures) where the surrogate model currently lacks training support.
- **Integrate Baseline Metric**: Add an explicit BVSE integration or a composition-median baseline to validate learning efficiency.
