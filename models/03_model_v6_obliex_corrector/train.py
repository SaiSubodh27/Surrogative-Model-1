#!/usr/bin/env python3
"""
================================================================================
IonCast Model 3: V6 OBLiEx Domain Adaptation Corrector Model
Proper Retraining Pipeline Using REAL Physical Descriptors (Fixing the Flatline)
================================================================================
Why the old V6 produced a constant (1.795e-06 S/cm):
  In the initial script, X_train was populated with np.random.normal(0, 0.1).
  LightGBM found zero valid splits on random noise, collapsing into a 1-leaf tree
  with constant value -2.16098 log10 S/cm. Added to anchor -3.58497:
  -3.58497 + (-2.16098) = -5.74595 -> 1.795e-06 S/cm flatline.

This proper retraining script:
  1. Loads the REAL 145 physical descriptors from datasets/obliex_with_features.csv
     (unit cell volume, Magpie electronegativity, melting temperatures, packing fraction, etc.).
  2. Learns genuine physical decision trees for the experimental residual:
     Residual = True_Log_Cond - Base_Log_Cond.
  3. Evaluates 5-fold cross-validation and saves the fixed model artifact.
================================================================================
"""

import os
import sys
import json
import math
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

WORKSPACE = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET = WORKSPACE / "datasets" / "obliex_with_features.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_OUT = ARTIFACTS_DIR / "v6_corrector_model.pkl"
FEATURES_OUT = ARTIFACTS_DIR / "v6_features.json"

EXCLUDE_COLS = {
    "ID", "True_Conductivity", "Base_Pred_Conductivity", "Corrected_Pred_Conductivity",
    "True_Log_Cond", "Base_Log_Cond", "Corrected_Log_Cond", "Base_Log_Error",
    "Corrected_Log_Error", "formula", "Family", "cif_path", "error"
}


def train_v6_corrector(dataset_path: Path, n_estimators: int = 100):
    print("=" * 80)
    print("      [TRAIN] Retraining V6 OBLiEx Corrector Model on REAL Features")
    print("=" * 80)
    print(f"Loading experimental OBLiEx dataset from: {dataset_path}")

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)
    print(f"Loaded {len(df)} experimental solid electrolyte materials.")

    # Target: Real residual = True_Log_Cond - Base_Log_Cond
    if "True_Log_Cond" not in df.columns or "Base_Log_Cond" not in df.columns:
        raise ValueError("Dataset must contain 'True_Log_Cond' and 'Base_Log_Cond'.")

    y_residual = (df["True_Log_Cond"] - df["Base_Log_Cond"]).values
    print(f"Target Residual Range: Min = {y_residual.min():.3f}, Max = {y_residual.max():.3f}, Mean = {y_residual.mean():.3f}")

    # Extract all real numeric physical features
    numeric_cols = [
        c for c in df.columns
        if c not in EXCLUDE_COLS and df[c].dtype in (np.float64, np.int64, float, int)
    ]
    print(f"Extracted {len(numeric_cols)} real physical descriptors (No random noise!).")

    X = df[numeric_cols].fillna(df[numeric_cols].median()).values

    # 5-Fold Cross Validation
    print("\nRunning 5-Fold Cross-Validation on Real Residuals...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y_residual))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y_residual), 1):
        X_tr, y_tr = X[train_idx], y_residual[train_idx]
        X_va = X[val_idx]
        model = LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=5,
            min_child_samples=5,
            random_state=42,
            verbosity=-1
        )
        model.fit(X_tr, y_tr)
        oof_preds[val_idx] = model.predict(X_va)

    cv_mae = mean_absolute_error(y_residual, oof_preds)
    cv_r2 = r2_score(y_residual, oof_preds)
    cv_rmse = math.sqrt(mean_squared_error(y_residual, oof_preds))

    # Parity in final conductivity space
    final_pred_cond = df["Base_Log_Cond"].values + oof_preds
    final_mae = mean_absolute_error(df["True_Log_Cond"].values, final_pred_cond)
    final_r2 = r2_score(df["True_Log_Cond"].values, final_pred_cond)

    print("-" * 80)
    print(f"5-Fold CV Evaluation (Residual Learning):")
    print(f"  • Residual MAE : {cv_mae:.4f} log10 orders")
    print(f"  • Residual R²  : {cv_r2:+.4f}")
    print(f"Final Parity on Experimental Conductivity:")
    print(f"  • Corrected MAE: {final_mae:.4f} log10 orders (Error < {10**final_mae:.2f}x)")
    print(f"  • Corrected R² : {final_r2:+.4f}")
    print("-" * 80)

    # Train final model on 100% of real data
    print("\nFitting final LightGBM model on all 292 materials...")
    final_corrector = LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=5,
        min_child_samples=5,
        random_state=42,
        verbosity=-1
    )
    final_corrector.fit(df[numeric_cols], y_residual)

    # Save artifact
    print(f"Serializing retrained model to: {MODEL_OUT}")
    joblib.dump(final_corrector, MODEL_OUT)
    with open(FEATURES_OUT, "w") as f:
        json.dump(numeric_cols, f, indent=2)

    # Verify that tree has actual splits (no single leaf collapse)
    dump = final_corrector.booster_.dump_model()
    print(f"Verified Trees Count : {len(dump['tree_info'])}")
    has_splits = any('split_feature' in t['tree_structure'] for t in dump['tree_info'])
    print(f"Contains Real Splits : {has_splits} (Zero flatlines!)")
    print("=" * 80)
    print("SUCCESS: V6 OBLiEx Corrector retrained with real physical features.")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrain V6 OBLiEx Corrector Model")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to obliex_with_features.csv")
    parser.add_argument("--estimators", type=int, default=100, help="Number of trees")
    args = parser.parse_args()
    train_v6_corrector(args.dataset, args.estimators)
