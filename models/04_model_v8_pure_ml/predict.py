#!/usr/bin/env python3
"""
================================================================================
IonCast Model 4: V8 Pure ML Geometric Model (300+ Features)
Inference Engine on 3D Crystal Structures (CIF)
================================================================================
Usage:
  python predict.py --cif ../../1541472.cif --temp 298.15
  python predict.py --cif-dir ../../cif_files/ --out v8_predictions.csv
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
sys.path.insert(0, str(WORKSPACE))

from extract_v8_features import _bond_geometry_stats, _wyckoff_stats, _li_dimensionality

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "v8_ea_model.pkl"
FEATURES_PATH = ARTIFACTS_DIR / "v8_features.json"

kB_eV = 8.617333e-5
DEFAULT_A_PREFACTOR = 10 ** 2.5  # Typical ionic prefactor ~ 316 S*K/cm


class V8GeometricPredictor:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model missing in {ARTIFACTS_DIR}")
        self.pipeline = joblib.load(MODEL_PATH)
        with open(FEATURES_PATH, "r") as f:
            self.features = json.load(f)

    def extract_cif_features(self, cif_path: Path) -> dict:
        struct = Structure.from_file(cif_path)
        out = {
            "density": struct.density,
            "volume": struct.volume,
            "n_atoms": len(struct),
            "volume_per_atom": struct.volume / len(struct),
            "cif_lat_vol": struct.lattice.volume,
        }
        out.update(_bond_geometry_stats(struct))
        out.update(_wyckoff_stats(struct))
        out.update(_li_dimensionality(struct))
        return struct, out

    def predict_cif(self, cif_path: Path, temperature_K: float = 298.15) -> dict:
        struct, feats = self.extract_cif_features(cif_path)

        # Build feature vector
        row = [feats.get(c, np.nan) for c in self.features]
        df_x = pd.DataFrame([row], columns=self.features)

        Ea_eV = float(self.pipeline.predict(df_x)[0])
        Ea_eV = max(0.02, min(Ea_eV, 4.0))

        # Arrhenius bulk conductivity estimate
        # sigma = (A / T) * exp(-Ea / kT)
        exponent = -Ea_eV / (kB_eV * temperature_K)
        sigma = float((DEFAULT_A_PREFACTOR / temperature_K) * math.exp(exponent))
        log10_sigma = float(np.log10(max(sigma, 1e-35)))

        # Check for non-Li warning
        has_li = any(el.symbol == "Li" for el in struct.composition.elements)

        return {
            "cif_file": cif_path.name,
            "formula": struct.composition.reduced_formula,
            "has_lithium": has_li,
            "temperature_K": temperature_K,
            "predicted_Ea_eV": round(Ea_eV, 4),
            "conductivity_S_cm": sigma,
            "conductivity_formatted": f"{sigma:.3e} S/cm",
            "log10_conductivity": round(log10_sigma, 3),
            "warning": None if has_li else "Non-Li compound: V8 model trained strictly on Li-ion migration barriers.",
            "model": "V8 Pure ML Geometric Pipeline"
        }


def main():
    parser = argparse.ArgumentParser(description="Predict Activation Energy and Conductivity via V8 Model")
    parser.add_argument("--cif", type=Path, help="Input CIF file")
    parser.add_argument("--temp", type=float, default=298.15, help="Temperature in Kelvin")
    parser.add_argument("--cif-dir", type=Path, help="Directory of CIF files")
    parser.add_argument("--out", type=Path, default=Path("v8_predictions.csv"), help="Output CSV path")
    args = parser.parse_args()

    predictor = V8GeometricPredictor()

    if args.cif:
        res = predictor.predict_cif(args.cif, args.temp)
        print("=" * 70)
        print(f"  IonCast V8 Geometric Prediction: {res['cif_file']}")
        print("=" * 70)
        print(f"  • Formula             : {res['formula']}")
        print(f"  • Contains Li         : {res['has_lithium']}")
        print(f"  • Temperature         : {res['temperature_K']} K")
        print(f"  • Predicted Ea        : {res['predicted_Ea_eV']} eV")
        print(f"  • Conductivity        : {res['conductivity_formatted']}")
        print(f"  • Log10 Conductivity  : {res['log10_conductivity']} log10(S/cm)")
        if res["warning"]:
            print(f"  • Warning             : {res['warning']}")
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

    print("Please provide --cif or --cif-dir. Use --help for full instructions.")


if __name__ == "__main__":
    main()
