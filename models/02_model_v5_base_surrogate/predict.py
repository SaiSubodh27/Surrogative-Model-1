#!/usr/bin/env python3
"""
================================================================================
IonCast Model 2: V5 Base Surrogate Arrhenius Model (343 Features)
Inference CLI from 3D CIF Structure
================================================================================
Usage:
  python predict.py --cif ../../1541472.cif --temp 298.15
  python predict.py --cif-dir ../../cif_files/ --out v5_predictions.csv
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
from pymatgen.core import Structure
import joblib

WORKSPACE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE / "Ionic_Conductivity_Predictor"))

from predict_ionic_conductivity import (
    extract_obliex_style_features,
    align_features,
    AlignOpts,
    expected_columns,
    numeric_only,
    compute_relative_features
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
BASE_MODELS_PATH = ARTIFACTS_DIR / "v5_base_models.pkl"
META_MODEL_PATH = ARTIFACTS_DIR / "v5_meta_model.pkl"
MODEL_A_PATH = ARTIFACTS_DIR / "v5_model2_A.pkl"
QT_PATH = ARTIFACTS_DIR / "v5_quantile_transformer.pkl"
MLP_PATH = ARTIFACTS_DIR / "v5_mlp_models.pkl"

kB_eV = 8.617333e-5


class V5BaseSurrogatePredictor:
    def __init__(self):
        if not BASE_MODELS_PATH.exists():
            raise FileNotFoundError(f"V5 model files missing in {ARTIFACTS_DIR}")
        self.base_models = joblib.load(BASE_MODELS_PATH)
        self.meta_model = joblib.load(META_MODEL_PATH)
        self.model_A = joblib.load(MODEL_A_PATH)
        self.qt = joblib.load(QT_PATH) if QT_PATH.exists() else None
        self.mlp_models = joblib.load(MLP_PATH) if MLP_PATH.exists() else {}

    def predict_cif(self, cif_path: Path, temperature_K: float = 298.15) -> dict:
        structure, raw_features, rep = extract_obliex_style_features(cif_path)
        numeric = numeric_only(raw_features)
        
        # Prefactor log10(A) prediction
        opts = AlignOpts(strict=False, max_default_frac=0.85)
        df_A, diag_A = align_features(numeric, expected_columns(self.model_A), opts)
        pred_log10_A = float(self.model_A.predict(df_A)[0])
        A_prefactor = 10 ** pred_log10_A

        # Base models for Ea
        base_preds = []
        for name, m in self.base_models.items():
            df_m, diag_m = align_features(numeric, expected_columns(m), opts)
            base_preds.append(float(m.predict(df_m)[0]))

        # Meta-stacking
        stack_X = np.array([base_preds])
        meta_log = float(self.meta_model.predict(stack_X)[0])
        Ea_eV = float(np.clip(np.expm1(meta_log) / 10.0, 0.01, 4.5))

        # Arrhenius conductivity
        exponent = -Ea_eV / (kB_eV * temperature_K)
        sigma = float(A_prefactor * math.exp(exponent))
        log10_sigma = float(np.log10(max(sigma, 1e-35)))

        return {
            "cif_file": cif_path.name,
            "formula": structure.composition.reduced_formula,
            "space_group": structure.get_space_group_info()[0],
            "density_g_cm3": round(float(structure.density), 3),
            "temperature_K": temperature_K,
            "Ea_eV": round(Ea_eV, 4),
            "log10_A": round(pred_log10_A, 3),
            "conductivity_S_cm": sigma,
            "conductivity_formatted": f"{sigma:.3e} S/cm",
            "log10_conductivity": round(log10_sigma, 3),
            "model": "V5 Base Surrogate (Arrhenius Ensemble)"
        }


def main():
    parser = argparse.ArgumentParser(description="Predict Ionic Conductivity using V5 Base Surrogate Model")
    parser.add_argument("--cif", type=Path, help="Path to input .cif file")
    parser.add_argument("--temp", type=float, default=298.15, help="Temperature in Kelvin (default 298.15 K)")
    parser.add_argument("--cif-dir", type=Path, help="Folder containing .cif files for batch inference")
    parser.add_argument("--out", type=Path, default=Path("v5_predictions.csv"), help="Output CSV path")
    args = parser.parse_args()

    predictor = V5BaseSurrogatePredictor()

    if args.cif:
        res = predictor.predict_cif(args.cif, args.temp)
        print("=" * 70)
        print(f"  IonCast V5 Base Surrogate Prediction: {res['cif_file']}")
        print("=" * 70)
        print(f"  • Formula             : {res['formula']}")
        print(f"  • Space Group         : {res['space_group']}")
        print(f"  • Density             : {res['density_g_cm3']} g/cm³")
        print(f"  • Activation Energy   : {res['Ea_eV']} eV")
        print(f"  • Log10(A) Prefactor  : {res['log10_A']}")
        print(f"  • Ionic Conductivity  : {res['conductivity_formatted']}")
        print(f"  • Log10 Conductivity  : {res['log10_conductivity']} log10(S/cm)")
        print("=" * 70)
        return

    if args.cif_dir:
        cifs = sorted(args.cif_dir.glob("*.cif"))
        rows = []
        for c in cifs:
            try:
                rows.append(predictor.predict_cif(c, args.temp))
            except Exception as e:
                rows.append({"cif_file": c.name, "error": str(e)})
        df = pd.DataFrame(rows)
        df.to_csv(args.out, index=False)
        print(f"Batch prediction completed for {len(rows)} CIF files -> {args.out}")
        return

    print("Please supply --cif or --cif-dir. Use --help for full instructions.")


if __name__ == "__main__":
    main()
