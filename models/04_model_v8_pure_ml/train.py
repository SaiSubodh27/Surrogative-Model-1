#!/usr/bin/env python3
"""
================================================================================
IonCast Model 4: V8 Pure ML Geometric Model (300+ Features)
Training Pipeline on 9,956 NEB Simulation Barriers
================================================================================
Target: Minimum Migration Barrier min_barrier (Ea in eV)
Features: Bond geometries, Wyckoff site distributions, voronoi neighbor statistics,
          and elemental Magpie representations.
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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

WORKSPACE = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET = WORKSPACE / "datasets" / "v8_training_dataset.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_OUT = ARTIFACTS_DIR / "v8_ea_model.pkl"
FEATURES_OUT = ARTIFACTS_DIR / "v8_features.json"

EXCLUDE_COLS = {
    "material_id", "formula_pretty", "volume_change_pct", "thermal_stability",
    "min_barrier", "log10_conductivity_300K", "diffusion_coefficient_300K",
    "electronic_conductivity_category", "mean_barrier", "max_barrier",
    "num_hops", "time_seconds", "li_transference_number", "transference_category",
    "barrier_spread", "cif_path", "error"
}


def train_v8_model(dataset_path: Path, n_estimators: int = 300):
    print("=" * 80)
    print("      [TRAIN] IonCast V8 Pure ML Geometric Pipeline (300+ Features)")
    print("=" * 80)
    print(f"Loading V8 training dataset from: {dataset_path}")

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)
    target = "min_barrier"
    df = df.dropna(subset=[target])
    df = df[(df[target] >= 0.01) & (df[target] <= 5.0)].copy()

    feature_cols = [
        c for c in df.columns
        if c not in EXCLUDE_COLS and df[c].dtype in (np.float64, np.int64, float, int)
    ]
    print(f"Loaded {len(df)} samples with {len(feature_cols)} clean geometric descriptors.")

    X = df[feature_cols].values
    y = df[target].values

    # 5-Fold Cross Validation
    print("\nRunning 5-Fold Cross Validation on Activation Barrier (min_barrier)...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va = X[val_idx]
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42))
        ])
        pipe.fit(X_tr, y_tr)
        oof_preds[val_idx] = pipe.predict(X_va)

    cv_mae = mean_absolute_error(y, oof_preds)
    cv_rmse = math.sqrt(mean_squared_error(y, oof_preds))
    cv_r2 = r2_score(y, oof_preds)

    print("-" * 80)
    print(f"5-Fold CV Results (min_barrier Ea target):")
    print(f"  • MAE  : {cv_mae:.4f} eV")
    print(f"  • RMSE : {cv_rmse:.4f} eV")
    print(f"  • R²   : {cv_r2:+.4f}")
    print("-" * 80)

    # Train final model on full data
    print("\nFitting final ExtraTrees pipeline on 100% data...")
    final_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesRegressor(n_estimators=n_estimators, max_depth=16, n_jobs=-1, random_state=42))
    ])
    final_pipeline.fit(X, y)

    # Save artifacts
    print(f"\nSerializing trained V8 model to: {MODEL_OUT}")
    joblib.dump(final_pipeline, MODEL_OUT)
    with open(FEATURES_OUT, "w") as f:
        json.dump(feature_cols, f, indent=2)

    print(f"Saved: {MODEL_OUT.name} ({MODEL_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved: {FEATURES_OUT.name} ({len(feature_cols)} features)")
    print("=" * 80)
    print("SUCCESS: V8 Pure ML Geometric Model training complete.")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IonCast V8 Model")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to v8_training_dataset.csv")
    parser.add_argument("--estimators", type=int, default=300, help="Number of trees")
    args = parser.parse_args()
    train_v8_model(args.dataset, args.estimators)
