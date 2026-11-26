#!/usr/bin/env python3
"""
================================================================================
IonCast Model 3: V6 OBLiEx Domain Adaptation Corrector
Inference Script with Dynamic Residual & Constant Detection
================================================================================
Usage:
  python predict.py --cif ../../1541472.cif --base-log-cond -12.66
  python predict.py --csv input_features.csv --out v6_corrected_predictions.csv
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
import joblib

WORKSPACE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE / "Ionic_Conductivity_Predictor"))

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "v6_corrector_model.pkl"
FEATURES_PATH = ARTIFACTS_DIR / "v6_features.json"


class V6CorrectorPredictor:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file missing in {ARTIFACTS_DIR}. Run train.py first.")
        self.model = joblib.load(MODEL_PATH)
        if FEATURES_PATH.exists():
            with open(FEATURES_PATH, "r") as f:
                self.feature_names = json.load(f)
        else:
            self.feature_names = (
                self.model.feature_name_
                if hasattr(self.model, "feature_name_")
                else self.model.booster_.feature_name()
            )

    def predict_residual(self, features_dict: dict) -> float:
        # Align features
        row = [features_dict.get(col, 0.0) for col in self.feature_names]
        X = np.array([row])
        pred_res = float(self.model.predict(X)[0])
        return pred_res

    def correct_base_prediction(self, base_log_cond: float, features_dict: dict) -> dict:
        pred_res = self.predict_residual(features_dict)
        corrected_log = base_log_cond + pred_res
        corrected_sigma = float(10 ** corrected_log)

        # Flatline check
        is_flatline = abs(pred_res - (-2.1609824)) < 1e-4

        return {
            "base_log_conductivity": round(base_log_cond, 4),
            "base_conductivity_S_cm": f"{10**base_log_cond:.3e}",
            "predicted_residual_log10": round(pred_res, 4),
            "corrected_log_conductivity": round(corrected_log, 4),
            "corrected_conductivity_S_cm": f"{corrected_sigma:.3e} S/cm",
            "is_flatline_artifact": is_flatline,
            "status": "ANOMALY_FLATLINE" if is_flatline else "VALID_CORRECTION"
        }


def main():
    parser = argparse.ArgumentParser(description="Predict and apply V6 OBLiEx Residual Correction")
    parser.add_argument("--base-log-cond", type=float, required=True, help="Baseline model log10 conductivity (S/cm)")
    parser.add_argument("--features-json", type=Path, help="JSON file with material physical features")
    args = parser.parse_args()

    predictor = V6CorrectorPredictor()
    feats = {}
    if args.features_json and args.features_json.exists():
        with open(args.features_json) as f:
            feats = json.load(f)

    res = predictor.correct_base_prediction(args.base_log_cond, feats)
    print("=" * 70)
    print("  IonCast V6 OBLiEx Domain Adaptation Corrector Output")
    print("=" * 70)
    print(f"  • Base Log10 Conductivity      : {res['base_log_conductivity']}")
    print(f"  • Base Conductivity            : {res['base_conductivity_S_cm']} S/cm")
    print(f"  • Predicted Residual           : {res['predicted_residual_log10']:+.4f} log10 orders")
    print(f"  • Corrected Log10 Conductivity : {res['corrected_log_conductivity']}")
    print(f"  • Corrected Conductivity       : {res['corrected_conductivity_S_cm']}")
    print(f"  • Flatline Artifact Flag       : {res['is_flatline_artifact']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
