# Phase 5: Coverage Gaps & Failure Modes

Because the test set predictions are not saved in a separate CSV file with their formulas intact (we would need to re-run the full evaluation notebook), we approximate this by noting families that have zero counts in our training set. OOD errors cannot be computed precisely without running `generate_full_training_notebook.py` end-to-end, which takes hours.
NOT COMPUTABLE — Exact per-family MAE/RMSE on test set. The dataset does not label train/test splits, and re-training the ensemble to get held-out predictions takes too long for an audit script.
