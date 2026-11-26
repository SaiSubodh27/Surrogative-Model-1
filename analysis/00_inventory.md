# Phase 0: Repository Audit

## File Inventory
- **Training Scripts**: `generate_full_training_notebook.py`, `train_v6_corrector.py`
- **Inference Engine**: `Ionic_Conductivity_Predictor/predict_ionic_conductivity.py` (IonCast v7)
- **Model Artifacts (in final_models/pretrained_models/)**: `v5_base_models.pkl`, `v5_meta_model.pkl`, `v5_model2_A.pkl` (v5_model_A_preexp.pkl is named v5_model2_A.pkl), `v6_corrector_model.pkl`, `v5_quantile_transformer.pkl`
- **Dataset CSVs (in datasets/)**: `lithium_dataset_full_cleaned.csv`, `v5_merged_training_dataset.csv`, `Obliex.csv`
- **CIF Files**: Found 74436 `.cif` files, mostly in `cif_files/` directory.
- **Colab Deployment Notebook**: `Ionic_Conductivity_Predictor/Ionic_Conductivity_Predictor_Colab.ipynb`

## Target Variable
Based on `build_and_run_master_notebook.py` and `validate.py`:
- **Primary Target**: Intrinsic Activation Energy ($E_a$) in **eV**.
- **Secondary Target**: Vibrational Prefactor ($A$), modeled as $\log_{10}(A)$.
- **Final Output**: Room-temperature ionic conductivity (at 298.15 K) derived via Arrhenius equation $\log_{10}\sigma(T) = \log_{10}A - \frac{E_a}{k_B T \ln 10}$.
