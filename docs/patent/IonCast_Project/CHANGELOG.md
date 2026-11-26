# 📜 IonCast Version History & Changelog

## [v6.0.0] - 2026-04-16 (Current Production Release)

### Added
- **Interactive Web Dashboard**: Integrated 4-page Material Design 3 Stitch UI connected to Flask REST API (`server.py`) on port 5000.
- **Residual Error Corrector (`v6_corrector_model.pkl`)**: Added domain adaptation model to correct systematic prediction shifts when moving from computational DFT data to real experimental solid-state electrolytes.
- **Multi-Metric Candidate Ranking Engine**: Added High Energy Stability (HES), Diffusion Rate Factor (DRF), Transport Efficiency Factor (TEF), and Transport Figure of Merit (TFI) metrics for electrolyte candidate prioritization.
- **Automated Sample Traceability (`tools/explain_sample.py`)**: CLI tool to generate 360° `SHOW_ME_HOW_REPORT.md` for any sample ID.

### Changed
- **Zero-Leakage Scaler Pipeline**: Refactored `QuantileTransformer` and `StandardScaler` to ensure fit strictly occurs on training split (`lithium_dataset_full_cleaned.csv`), preventing evaluation set data leakage.
- **Standardized Directory Structure**: Consolidated scattered notebooks and scripts into the authoritative `IonCast_Project/` layout.

---

## [v5.0.0] - 2026-03-01

### Added
- **Dual-Model Stack Architecture**:
  - **Model 1**: Stacked Ensemble (7 base models: RandomForest, ExtraTrees, GradientBoosting, XGBoost, LightGBM, CatBoost, Ridge) + Ridge Meta-Regressor predicting Activation Energy ($E_a$).
  - **Model 2**: LightGBM regressor predicting Pre-exponential Factor ($\log_{10}(A)$).
- **343-Feature Vector Engine (`Feature_Extraction_343.py`)**: Expanded feature generation from 53 matminer features to 343 comprehensive elemental, crystal geometry, electronic, mechanical, and non-linear combination descriptors.

---

## [v4.0.0] - 2026-01-15

### Added
- Initial 53-feature extraction pipeline using `matminer` element composition and lattice statistics.
- Single-target LightGBM models trained on 9,956 computational lithium-bearing materials.
- Baseline Arrhenius formula evaluation at $T = 300\text{K}$.
