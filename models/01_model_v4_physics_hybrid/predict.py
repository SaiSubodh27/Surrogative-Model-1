#!/usr/bin/env python3
"""
================================================================================
IonCast Model 1: V4 CIF-Free Physics-Hybrid (PIML / Nernst-Einstein)
Inference Engine for Fast Stoichiometric Screening
================================================================================
Usage:
  python predict.py --formula Li3TbCl6 --carrier Li --temp 298.15
  python predict.py --formula "Na3Zr2Si2PO12" --carrier Na
  python predict.py --formula "BaZr0.9Y0.1O2.68" --carrier H
  python predict.py --csv input_materials.csv --out predictions.csv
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
from pymatgen.core import Composition, Element
import joblib

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "cif_free_piml_ea_model.pkl"
FEATURES_PATH = ARTIFACTS_DIR / "cif_free_piml_features.json"

# Physical Constants
kB = 1.380649e-23       # J / K
kB_eV = 8.617333e-5     # eV / K
q_e = 1.602176634e-19   # C
N_A = 6.02214076e23     # mol^-1

# Mobile ion charges & jump parameters
ION_CHARGES = {
    "Li": 1.0, "Na": 1.0, "K": 1.0, "H": 1.0, "Ag": 1.0, "Cu": 1.0,
    "O": 2.0, "Mg": 2.0, "Ca": 2.0, "F": 1.0, "Cl": 1.0
}
D0_DEFAULT = 1.5e-3  # cm^2/s

from train import featurize_formula, FEATURE_NAMES


class V4PhysicsHybridPredictor:
    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"Model weights not found at: {model_path}. Run train.py first.")
        self.model = joblib.load(model_path)
        with open(FEATURES_PATH, "r") as f:
            self.features = json.load(f)

    def predict_one(
        self,
        formula_str: str,
        mobile_ion: str = "Li",
        temperature_K: float = 298.15,
        density_g_cm3: float = None,
        haven_ratio: float = 1.0
    ) -> dict:
        comp = Composition(formula_str)
        clean_ion = mobile_ion.replace("+", "").replace("-", "").strip()

        # 1. Feature Extraction
        feats = featurize_formula(formula_str, mobile_ion=clean_ion)
        X = pd.DataFrame([feats])[self.features].values

        # 2. Activation Energy Prediction (eV)
        Ea_eV = float(self.model.predict(X)[0])
        Ea_eV = max(0.05, min(Ea_eV, 3.5))

        # 3. Carrier Density Estimation
        M_mol = float(comp.weight)
        n_mobile_atoms = float(comp.get(clean_ion, 0.0))
        if n_mobile_atoms == 0.0:
            n_mobile_atoms = 1.0

        if density_g_cm3 is None or density_g_cm3 <= 0:
            # Stoichiometric packing heuristic: rho ~ M_mol / (V_atom * N_atoms * N_A)
            density_g_cm3 = max(1.5, min(M_mol / (sum(comp.values()) * 18.0), 8.5))

        n_cm3 = (density_g_cm3 * N_A * n_mobile_atoms) / M_mol

        # 4. Bounded Nernst-Einstein Diffusion Coefficient
        z = ION_CHARGES.get(clean_ion, 1.0)
        q = z * q_e
        D_cm2_s = D0_DEFAULT * math.exp(-Ea_eV / (kB_eV * temperature_K))

        # 5. Conductivity Calculation
        # sigma (S/cm) = (n * q^2 * D) / (kB * T * H_R)
        sigma_S_cm = (n_cm3 * (q ** 2) * D_cm2_s) / (kB * temperature_K * haven_ratio)
        log10_sigma = float(np.log10(max(sigma_S_cm, 1e-35)))

        return {
            "formula": comp.reduced_formula,
            "mobile_ion": clean_ion,
            "charge_z": z,
            "temperature_K": temperature_K,
            "density_g_cm3": round(density_g_cm3, 3),
            "carrier_concentration_cm3": f"{n_cm3:.3e}",
            "activation_energy_eV": round(Ea_eV, 4),
            "diffusion_coefficient_cm2_s": f"{D_cm2_s:.3e}",
            "conductivity_S_cm": sigma_S_cm,
            "conductivity_formatted": f"{sigma_S_cm:.3e} S/cm",
            "log10_conductivity": round(log10_sigma, 3),
            "model": "V4 Physics-Hybrid (PIML Nernst-Einstein)"
        }


def main():
    parser = argparse.ArgumentParser(description="Predict Ionic Conductivity using V4 Physics-Hybrid Model")
    parser.add_argument("--formula", type=str, help="Chemical formula string (e.g. Li3TbCl6, Na3Zr2Si2PO12)")
    parser.add_argument("--carrier", type=str, default="Li", help="Mobile carrier ion (Li, Na, H, O, F)")
    parser.add_argument("--temp", type=float, default=298.15, help="Temperature in Kelvin (default 298.15 K)")
    parser.add_argument("--density", type=float, default=None, help="Optional density in g/cm3")
    parser.add_argument("--csv", type=Path, help="Input CSV file with 'formula' and optional 'carrier' columns")
    parser.add_argument("--out", type=Path, default=Path("v4_predictions.csv"), help="Output CSV path")
    args = parser.parse_args()

    predictor = V4PhysicsHybridPredictor()

    if args.formula:
        res = predictor.predict_one(
            formula_str=args.formula,
            mobile_ion=args.carrier,
            temperature_K=args.temp,
            density_g_cm3=args.density
        )
        print("=" * 70)
        print(f"  IonCast V4 Physics-Hybrid Prediction: {res['formula']}")
        print("=" * 70)
        print(f"  • Working Ion         : {res['mobile_ion']} (charge +{res['charge_z']})")
        print(f"  • Temperature         : {res['temperature_K']} K")
        print(f"  • Estimated Density   : {res['density_g_cm3']} g/cm³")
        print(f"  • Carrier Density     : {res['carrier_concentration_cm3']} ions/cm³")
        print(f"  • Activation Energy   : {res['activation_energy_eV']} eV")
        print(f"  • Diffusivity D       : {res['diffusion_coefficient_cm2_s']} cm²/s")
        print(f"  • Ionic Conductivity  : {res['conductivity_formatted']}")
        print(f"  • Log10 Conductivity  : {res['log10_conductivity']} log10(S/cm)")
        print("=" * 70)
        return

    if args.csv:
        df_in = pd.read_csv(args.csv)
        if "formula" not in df_in.columns:
            raise ValueError("Input CSV must contain a 'formula' column.")
        
        results = []
        for _, row in df_in.iterrows():
            carrier = str(row.get("carrier", args.carrier))
            dens = float(row.get("density", 0)) if "density" in row and not pd.isna(row["density"]) else None
            temp = float(row.get("temp", args.temp))
            res = predictor.predict_one(str(row["formula"]), mobile_ion=carrier, temperature_K=temp, density_g_cm3=dens)
            results.append(res)
        
        df_out = pd.DataFrame(results)
        df_out.to_csv(args.out, index=False)
        print(f"Processed {len(df_out)} materials. Predictions saved to: {args.out}")
        return

    print("Please provide either --formula or --csv. Use --help for full instructions.")


if __name__ == "__main__":
    main()
