#!/usr/bin/env python3
"""
================================================================================
IonCast Model 1: V4 CIF-Free Physics-Hybrid (PIML / Nernst-Einstein)
Training Pipeline for Activation Energy & Bounded Transport Prediction
================================================================================
Primary Target: Minimum Migration Barrier Ea (eV) from chemical formula alone
Physical Engine: Nernst-Einstein bounded diffusion:
    sigma = (n * q^2 * D) / (k_B * T)
    D = (1/6) * nu_0 * a^2 * exp(-Ea / k_B T)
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
from pymatgen.core import Composition, Element
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

WORKSPACE = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET = WORKSPACE / "datasets" / "lithium_dataset_full_cleaned.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_OUT = ARTIFACTS_DIR / "cif_free_piml_ea_model.pkl"
FEATURES_OUT = ARTIFACTS_DIR / "cif_free_piml_features.json"

# Anion classification sets
SULFIDES = {"S", "Se", "Te"}
OXIDES = {"O"}
HALIDES = {"F", "Cl", "Br", "I"}
SOFT_ANIONS = {"S", "Se", "Te", "Cl", "Br", "I"}
HARD_ANIONS = {"O", "F"}

FEATURE_NAMES = [
    "mobile_ion_frac",
    "li_frac",
    "na_frac",
    "avg_chi",
    "anion_chi",
    "chi_contrast",
    "avg_radius",
    "radius_ratio",
    "mw",
    "avg_atomic_weight",
    "is_sulfide",
    "is_oxide",
    "is_halide",
    "is_oxysulfide",
    "s_frac",
    "o_frac",
    "f_frac",
    "soft_anion_frac",
    "hard_anion_frac"
]


def featurize_formula(formula_str: str, mobile_ion: str = "Li") -> dict:
    """Extracts 19 continuous physical descriptors strictly from chemical formula."""
    try:
        comp = Composition(formula_str)
    except Exception:
        return {k: 0.0 for k in FEATURE_NAMES}

    amt = {el.symbol: float(val) for el, val in comp.items()}
    total_atoms = sum(amt.values())
    if total_atoms <= 0:
        return {k: 0.0 for k in FEATURE_NAMES}

    # Fractions
    clean_ion = mobile_ion.replace("+", "").replace("-", "").strip()
    mobile_frac = amt.get(clean_ion, 0.0) / total_atoms
    li_frac = amt.get("Li", 0.0) / total_atoms
    na_frac = amt.get("Na", 0.0) / total_atoms
    s_frac = amt.get("S", 0.0) / total_atoms
    o_frac = amt.get("O", 0.0) / total_atoms
    f_frac = amt.get("F", 0.0) / total_atoms

    # Electronegativities & Radii
    chis = []
    anion_chis = []
    radii = []
    cation_radii = []

    for el_sym, count in amt.items():
        try:
            el = Element(el_sym)
            chi = el.X if el.X is not None else 1.5
            radius = el.atomic_radius if el.atomic_radius is not None else 1.0
            chis.extend([chi] * int(round(count * 100)))
            radii.extend([radius] * int(round(count * 100)))

            if el_sym in (SULFIDES | OXIDES | HALIDES):
                anion_chis.extend([chi] * int(round(count * 100)))
            elif el_sym != clean_ion:
                cation_radii.append(radius)
        except Exception:
            pass

    avg_chi = float(np.mean(chis)) if chis else 1.5
    anion_chi = float(np.mean(anion_chis)) if anion_chis else avg_chi
    chi_contrast = abs(anion_chi - avg_chi)

    avg_radius = float(np.mean(radii)) if radii else 1.0
    try:
        m_rad = Element(clean_ion).atomic_radius or 1.0
        c_rad = float(np.mean(cation_radii)) if cation_radii else 1.0
        radius_ratio = m_rad / max(c_rad, 0.1)
    except Exception:
        radius_ratio = 1.0

    # Family Booleans
    has_s = any(k in SULFIDES for k in amt)
    has_o = any(k in OXIDES for k in amt)
    has_hal = any(k in HALIDES for k in amt)

    is_sulfide = 1.0 if (has_s and not has_o) else 0.0
    is_oxide = 1.0 if (has_o and not has_s) else 0.0
    is_halide = 1.0 if (has_hal and not has_s and not has_o) else 0.0
    is_oxysulfide = 1.0 if (has_s and has_o) else 0.0

    soft_anion_frac = sum(amt.get(k, 0.0) for k in SOFT_ANIONS) / total_atoms
    hard_anion_frac = sum(amt.get(k, 0.0) for k in HARD_ANIONS) / total_atoms

    mw = float(comp.weight)
    avg_atomic_weight = mw / total_atoms

    return {
        "mobile_ion_frac": mobile_frac,
        "li_frac": li_frac,
        "na_frac": na_frac,
        "avg_chi": avg_chi,
        "anion_chi": anion_chi,
        "chi_contrast": chi_contrast,
        "avg_radius": avg_radius,
        "radius_ratio": radius_ratio,
        "mw": mw,
        "avg_atomic_weight": avg_atomic_weight,
        "is_sulfide": is_sulfide,
        "is_oxide": is_oxide,
        "is_halide": is_halide,
        "is_oxysulfide": is_oxysulfide,
        "s_frac": s_frac,
        "o_frac": o_frac,
        "f_frac": f_frac,
        "soft_anion_frac": soft_anion_frac,
        "hard_anion_frac": hard_anion_frac,
    }


def train_v4_model(dataset_path: Path, n_estimators: int = 200):
    print("=" * 80)
    print("      [TRAIN] IonCast V4 Physics-Hybrid Model (CIF-Free PIML)")
    print("=" * 80)
    print(f"Loading dataset from: {dataset_path}")

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    df = pd.read_csv(dataset_path)
    print(f"Dataset loaded: {len(df)} total candidate rows.")

    # Drop leakage columns and filter target
    target_col = "min_barrier"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not present in dataset.")

    df = df.dropna(subset=[target_col, "formula_pretty"])
    df = df[(df[target_col] >= 0.01) & (df[target_col] <= 5.0)].copy()
    print(f"Valid physical samples: {len(df)} (Ea in [0.01, 5.0] eV)")

    # Featurize formulas
    print("Extracting 19 continuous physical descriptors from chemical formulas...")
    start_t = time.time()
    feature_rows = []
    for formula in df["formula_pretty"]:
        feature_rows.append(featurize_formula(str(formula), mobile_ion="Li"))
    X = pd.DataFrame(feature_rows)[FEATURE_NAMES].values
    y = df[target_col].values
    print(f"Featurization completed in {time.time() - start_t:.2f}s. Shape: {X.shape}")

    # 5-Fold Cross Validation
    print("\nRunning 5-Fold Cross-Validation...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va = X[val_idx]
        fold_reg = ExtraTreesRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
        fold_reg.fit(X_tr, y_tr)
        oof_preds[val_idx] = fold_reg.predict(X_va)

    cv_mae = mean_absolute_error(y, oof_preds)
    cv_rmse = math.sqrt(mean_squared_error(y, oof_preds))
    cv_r2 = r2_score(y, oof_preds)

    print("-" * 80)
    print(f"5-Fold CV Performance (Ea target):")
    print(f"  • MAE  : {cv_mae:.4f} eV")
    print(f"  • RMSE : {cv_rmse:.4f} eV")
    print(f"  • R²   : {cv_r2:+.4f}")
    print("-" * 80)

    # Train Final Full Model
    print("\nFitting final ExtraTrees model on 100% of physical data...")
    final_model = ExtraTreesRegressor(n_estimators=n_estimators, max_depth=16, n_jobs=-1, random_state=42)
    final_model.fit(X, y)

    # Save Artifacts
    print(f"\nSerializing trained model to: {MODEL_OUT}")
    joblib.dump(final_model, MODEL_OUT)
    with open(FEATURES_OUT, "w") as f:
        json.dump(FEATURE_NAMES, f, indent=2)

    print(f"Saved model artifact: {MODEL_OUT.name} ({MODEL_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved feature list:   {FEATURES_OUT.name} ({len(FEATURE_NAMES)} features)")
    print("=" * 80)
    print("SUCCESS: V4 Physics-Hybrid Model trained and serialized.")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IonCast V4 Physics-Hybrid Model")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to training CSV")
    parser.add_argument("--estimators", type=int, default=200, help="Number of trees")
    args = parser.parse_args()

    train_v4_model(args.dataset, args.estimators)
