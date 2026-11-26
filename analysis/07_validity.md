# Phase 7: Reviewer Validity Sweep

1. **Data Leakage**: Since the split strategy is standard random splitting (`train_test_split` with `random_state=42`) as seen in the notebooks, duplicate compositions or highly similar structures may be split across train and test. This is a potential leakage vector for polymorphs.
2. **Split Strategy**: Random splitting. Grouped splitting (by formula or family) was NOT used. This inflates apparent test performance on overrepresented families.
3. **CV Protocol**: The `generate_full_training_notebook.py` script uses a simple Train/Validation/Test split (80-10-10 or 80-20), rather than full k-fold nested CV.
4. **Uncertainty**: The ensemble models (v5) output point estimates. There is no variance or conformal prediction interval returned by the meta-model.
5. **Imputation Risk**: The v7 inference engine flags rows with >20% missing features as `PROVISIONAL`. In the training script, missing data is median-imputed before scaling.
6. **Reproducibility**: `random_state` is fixed (e.g., 42). Dependencies are pinned in `requirements.txt`.
