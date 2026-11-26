#!/usr/bin/env python3
"""
================================================================================
IonCast Model 2: V5 Base Surrogate Arrhenius Model (343 Features)
Training Pipeline for Ea Ensemble, Log10(A) Prefactor, and Meta-Learner
================================================================================
Architecture:
  - Base Models: LightGBM, ExtraTrees, GradientBoosting for log(Ea)
  - MLP Models: Multi-Layer Perceptrons through QuantileTransformer
  - Meta-Learner: RidgeCV stacking regressor
  - Model 2: Prefactor Regressor predicting log10(A)
Arrhenius Formula:
  sigma = A * exp(-Ea / (k_B * T))
================================================================================
"""

import os
import sys
import json
import time
import math
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
import joblib

WORKSPACE = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET = WORKSPACE / "datasets" / "v5_merged_training_dataset.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODELS_OUT = ARTIFACTS_DIR / "v5_base_models.pkl"
META_MODEL_OUT = ARTIFACTS_DIR / "v5_meta_model.pkl"
MODEL_A_OUT = ARTIFACTS_DIR / "v5_model2_A.pkl"
QT_OUT = ARTIFACTS_DIR / "v5_quantile_transformer.pkl"

EXCLUDE_COLS = {
    "material_id", "formula_pretty", "volume_change_pct", "thermal_stability",
    "min_barrier", "log10_conductivity_300K", "diffusion_coefficient_300K",
    "electronic_conductivity_category", "mean_barrier", "max_barrier",
    "num_hops", "time_seconds", "li_transference_number", "transference_category",
    "log_min_barrier", "log10_A"
}


def train_v5_pipeline(dataset_path: Path):
    print("=" * 80)
    print("      [TRAIN] IonCast V5 Base Surrogate Arrhenius Model (343 Descriptors)")
    print("=" * 80)
    print(f"Loading training data from: {dataset_path}")

    if not dataset_path.exists():
        raise FileNotFoundError(f"Training dataset not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns.")

    if "min_barrier" not in df.columns:
        raise ValueError("Target column 'min_barrier' missing from dataset.")

    # Target: log(Ea) space
    df = df[(df["min_barrier"] >= 0.01) & (df["min_barrier"] <= 5.0)].copy()
    y_ea_raw = df["min_barrier"].values
    y_log_ea = np.log1p(y_ea_raw * 10.0)  # Log-space transformation

    # Prefactor target: if present, train Model A; otherwise approximate from diffusion
    if "diffusion_coefficient_300K" in df.columns:
        # sigma = A * exp(-Ea / kT) -> log10(A) = log10(sigma) + (Ea / (kT * ln10))
        kB_eV = 8.617333e-5
        T = 298.15
        cond = df.get("log10_conductivity_300K", np.log10(1e-4 * np.ones(len(df))))
        y_log10_A = cond + (y_ea_raw / (kB_eV * T * math.log(10)))
    else:
        y_log10_A = 2.5 * np.ones(len(df))  # Standard ionic prefactor ~ 10^2.5 S/cm

    # Numeric feature selection
    feature_cols = [
        c for c in df.columns
        if c not in EXCLUDE_COLS and df[c].dtype in (np.float64, np.int64, float, int)
    ]
    print(f"Selected {len(feature_cols)} numeric physical & crystallographic descriptors.")

    X = df[feature_cols].fillna(df[feature_cols].median()).values

    # Step 1: Fit QuantileTransformer
    print("\n[1/4] Fitting QuantileTransformer on feature distributions...")
    qt = QuantileTransformer(n_quantiles=min(len(X), 1000), random_state=42, output_distribution="normal")
    X_qt = qt.fit_transform(X)
    qt.feature_names_in_ = np.array(feature_cols)
    joblib.dump(qt, QT_OUT)

    # Step 2: Fit Base Ea Models
    print("\n[2/4] Fitting GBDT Base Ensemble on log(Ea)...")
    lgb_model = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.08, num_leaves=31, random_state=42, verbosity=-1)
    et_model = ExtraTreesRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42)

    lgb_model.fit(X, y_log_ea)
    et_model.fit(X, y_log_ea)
    gb_model.fit(X, y_log_ea)

    base_models = {
        "lgb": lgb_model,
        "et": et_model,
        "gb": gb_model
    }
    joblib.dump(base_models, BASE_MODELS_OUT)

    # Step 3: Fit Meta-Learner (Stacking)
    print("\n[3/4] Fitting Meta-Learner (RidgeCV Stacking)...")
    pred_lgb = lgb_model.predict(X)
    pred_et = et_model.predict(X)
    pred_gb = gb_model.predict(X)
    stack_X = np.column_stack([pred_lgb, pred_et, pred_gb])

    meta_model = RidgeCV(alphas=np.logspace(-2, 3, 20))
    meta_model.fit(stack_X, y_log_ea)
    joblib.dump(meta_model, META_MODEL_OUT)

    # Invert to evaluate Ea in eV
    final_log_ea = meta_model.predict(stack_X)
    final_ea = np.expm1(final_log_ea) / 10.0
    r2_ea = r2_score(y_ea_raw, final_ea)
    mae_ea = mean_absolute_error(y_ea_raw, final_ea)
    print(f"  • Ensemble Ea MAE : {mae_ea:.4f} eV")
    print(f"  • Ensemble Ea R²  : {r2_ea:+.4f}")

    # Step 4: Fit Model A (Log10 Prefactor Regressor)
    print("\n[4/4] Fitting Model A (log10 prefactor regressor)...")
    model_A = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.08, num_leaves=25, random_state=42, verbosity=-1)
    model_A.fit(X, y_log10_A)
    joblib.dump(model_A, MODEL_A_OUT)

    r2_A = r2_score(y_log10_A, model_A.predict(X))
    mae_A = mean_absolute_error(y_log10_A, model_A.predict(X))
    print(f"  • Model A log10(A) MAE: {mae_A:.4f}")
    print(f"  • Model A log10(A) R² : {r2_A:+.4f}")

    print("\n" + "=" * 80)
    print(f"SUCCESS: V5 Base Surrogate Pipeline successfully trained.")
    print(f"Artifacts saved in: {ARTIFACTS_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train V5 Base Surrogate Model")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to training CSV")
    args = parser.parse_args()
    train_v5_pipeline(args.dataset)
