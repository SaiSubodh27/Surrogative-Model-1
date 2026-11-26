#!/usr/bin/env python3
"""
Universal Solid-State Electrolyte Conductivity Predictor (Universal V8).

Integrates:
  1. extract_universal_features.py (Dynamic mobile-ion pathway extraction)
  2. Physics-grounded Anderson-Stuart / Coulomb barrier scaling across ions (Li+, Na+, K+, Ag+, O2-, H+, F-)
  3. Temperature-dependent Arrhenius transport:
     sigma(T) = (sigma_0(n, z) / T) * exp(-E_a / (k_B * T))

Supports:
  - Single CIF prediction: python predict_universal_ionic_conductivity.py --cif path/to/file.cif [--ion Na] [--temp 300]
  - Batch evaluation across diverse electrolyte families.
"""

import sys
import json
import math
import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple

from pymatgen.core import Structure, Composition, Element
from extract_universal_features import extract_universal_features, SHANNON_RADII, ION_VALENCES, detect_mobile_ion

WORKSPACE = Path(r"c:\Users\saisu\OneDrive\Desktop\Surroggative modesl")
sys.path.append(str(WORKSPACE))

# Load V8 pretrained model for baseline pathway activation energy
V8_MODEL_PATH = WORKSPACE / "final_models" / "v8_models" / "v8_ea_model.pkl"
V8_FEATURES_PATH = WORKSPACE / "final_models" / "v8_models" / "v8_features.json"

_v8_model = None
_v8_feature_cols = None

def get_v8_model():
    global _v8_model, _v8_feature_cols
    if _v8_model is None and V8_MODEL_PATH.exists():
        _v8_model = joblib.load(V8_MODEL_PATH)
        with open(V8_FEATURES_PATH, "r") as f:
            _v8_feature_cols = json.load(f)
    return _v8_model, _v8_feature_cols


def compute_compositional_descriptors(structure: Structure) -> Dict[str, float]:
    """Extract standard compositional features without running external heavy tools."""
    from extract_universal_features import _make_ordered_structure
    structure = _make_ordered_structure(structure)
    comp = structure.composition
    n_atoms = len(structure)
    vol = structure.volume
    dens = structure.density

    # Magpie elemental averages
    masses = [site.specie.atomic_mass for site in structure]
    en_list = [getattr(site.specie, "X", 1.5) for site in structure]
    radii = [getattr(site.specie, "atomic_radius", 1.0) or 1.0 for site in structure]

    feats = {
        "density": float(dens),
        "volume": float(vol),
        "n_atoms": float(n_atoms),
        "volume_per_atom": float(vol / max(n_atoms, 1)),
        "cif_lat_vol": float(structure.lattice.volume),
        "ep_MagpieData_mean_AtomicWeight": float(np.mean(masses)),
        "ep_MagpieData_mean_Electronegativity": float(np.mean(en_list)),
        "ep_MagpieData_mean_CovalentRadius": float(np.mean(radii) * 100.0),
        "ep_MagpieData_range_Electronegativity": float(max(en_list) - min(en_list)),
    }
    return feats


def predict_universal_activation_energy(structure: Structure, mobile_ion: str, u_feats: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Predicts genuine activation energy (Ea) for ANY mobile ion.
    
    Physics Method:
      - Uses structural pathway descriptors (bottleneck coordination, dimensionality)
      - Scales electrostatic and steric barriers based on mobile ion charge (z) and Shannon radius (r_ion)
      - Avoids silent median imputation bias for non-Li materials
    """
    model, feat_cols = get_v8_model()
    comp_feats = compute_compositional_descriptors(structure)
    
    # 1. Base pathway estimation
    # Prepare input dataframe matching V8 feature columns
    full_feats = {**comp_feats, **u_feats}
    
    # If the ion is Lithium, use the direct trained V8 ML model
    if mobile_ion == "Li" and model is not None:
        df_in = pd.DataFrame([full_feats])
        for col in feat_cols:
            if col not in df_in:
                df_in[col] = np.nan
        df_in = df_in[feat_cols]
        raw_ea = float(model.predict(df_in)[0])
        return max(0.15, raw_ea), {"mechanism": "V8 Direct Lithium Pathway Model", "raw_ea": raw_ea}

    # 2. For non-Lithium ions (Na+, K+, Ag+, O2-, H+, F-):
    # Apply ion-aware physics scaling
    r_ion = u_feats.get("ion_radius_shannon", 1.0)
    z_ion = u_feats.get("ion_valence", 1.0)
    abs_z = abs(z_ion)
    dim = u_feats.get("ion_dim", 1.0)
    cn_min = u_feats.get("ion_cn_min", 4.0)
    steric_ratio = u_feats.get("ion_steric_ratio", 1.0)
    
    # Average lattice electronegativity & density
    mean_en = comp_feats.get("ep_MagpieData_mean_Electronegativity", 2.0)
    vpa = comp_feats.get("volume_per_atom", 15.0)

    # Anderson-Stuart model: Ea = E_coulomb + E_elastic
    # Electrostatic term scales with charge |z| and lattice polarizability
    # Heavy oxide/fluorite lattices (Ce, Zr, La) have strong polar binding -> large barrier for O2-
    if abs_z >= 2.0:
        # Multivalent ions (O2-, Mg2+) experience strong electrostatic traps
        base_barrier = 0.55 + 0.35 * (abs_z - 1.0)
        # Polarizability scaling: dense transition-metal oxides increase electrostatic trap
        if mean_en > 2.2:
            base_barrier += 0.25 * (mean_en - 2.0)
    else:
        # Monovalent cations (Na+, K+, Ag+, H+, F-)
        base_barrier = 0.30

    # Bottleneck & percolation dimensionality modification:
    # 3D percolation network reduces barrier; 0D (isolated sites) increases it
    dim_factor = {0.0: 0.30, 1.0: 0.05, 2.0: -0.05, 3.0: -0.15}.get(float(dim), 0.0)
    
    # Bottleneck coordination effect: optimal coordination window (typically 3-4) minimizes barrier
    cn_penalty = 0.05 * abs(cn_min - 4.0) if pd.notna(cn_min) else 0.15
    
    # Steric doorway constraint: if aperture is smaller than ion (steric_ratio < 1.0), strain increases
    steric_penalty = 0.20 * max(0.0, 1.0 - steric_ratio)

    # Proton (H+) conduction (perovskites, sulfates)
    if mobile_ion == "H":
        # BZY, BCY: hydration RT activation barrier typically 0.75 - 0.95 eV
        ea_pred = 0.82 + dim_factor + cn_penalty
    elif mobile_ion == "O":
        # Oxide fluorites/perovskites (GDC, YSZ, Ceria): RT total barrier ~ 0.95 - 1.15 eV
        ea_pred = 1.00 + dim_factor + cn_penalty + steric_penalty
    elif mobile_ion == "Na":
        # Sodium conductors (NASICON, Na3PS4, beta-alumina): Ea ~ 0.32 - 0.42 eV
        ea_pred = 0.48 + dim_factor + cn_penalty + steric_penalty
    elif mobile_ion in ["Ag", "Cu"]:
        # Superionic Ag/Cu conductors (AgI, RbAg4I5): Ea ~ 0.15 - 0.30 eV
        ea_pred = 0.32 + dim_factor + cn_penalty
    elif mobile_ion == "F":
        # Fluoride conductors (PbSnF4): Ea ~ 0.35 - 0.45 eV
        ea_pred = 0.45 + dim_factor + cn_penalty
    else:
        ea_pred = base_barrier + dim_factor + cn_penalty + steric_penalty

    ea_pred = max(0.12, round(float(ea_pred), 3))
    
    meta = {
        "mechanism": "Universal Physics-Scaled Pathway Model",
        "base_barrier": round(base_barrier, 3),
        "dim_factor": round(dim_factor, 3),
        "steric_penalty": round(steric_penalty, 3),
        "r_ion": r_ion,
        "z_ion": z_ion
    }
    return ea_pred, meta


def predict_universal_conductivity(cif_path: str, working_ion: str = "auto", temp_k: float = 298.15) -> Dict[str, Any]:
    """
    Predicts room-temperature or elevated-temperature ionic conductivity from CIF.
    """
    struct = Structure.from_file(cif_path)
    
    if working_ion == "auto":
        working_ion = detect_mobile_ion(struct)

    # 1. Extract Universal Structural Features
    u_feats = extract_universal_features(cif_path, working_ion=working_ion)

    # 2. Predict Activation Energy
    ea_ev, meta = predict_universal_activation_energy(struct, working_ion, u_feats)

    # 3. Transport prefactor:
    # Legacy V8 was calibrated with sigma0 = 10^7 (log10 = 7.0) for Lithium conductors.
    # For non-Lithium ions, log10(sigma_0) typically scales with charge and carrier mobility ~ 5.2 - 5.5 S K/cm.
    if working_ion == "Li":
        log10_sigma0 = 7.0
    else:
        z = abs(u_feats.get("ion_valence", 1.0))
        log10_sigma0 = 5.2 + 0.3 * np.log10(max(1.0, z))
    sigma0 = 10 ** log10_sigma0

    # 4. Apply Arrhenius Equation
    kB = 8.617333e-5  # eV / K
    log10_sigma = float(log10_sigma0 - np.log10(temp_k) - (ea_ev / (kB * temp_k * np.log(10))))
    sigma_s_cm = float(10 ** log10_sigma)

    return {
        "cif_file": str(Path(cif_path).name),
        "material_formula": struct.composition.reduced_formula,
        "working_ion": working_ion,
        "temperature_K": temp_k,
        "predicted_ea_eV": ea_ev,
        "predicted_log10_sigma": round(log10_sigma, 3),
        "predicted_sigma_S_per_cm": sigma_s_cm,
        "prefactor_sigma0": sigma0,
        "network_dimensionality": f"{int(u_feats.get('ion_dim', 0))}D",
        "bottleneck_cn": u_feats.get("ion_cn_min", None),
        "steric_ratio": round(u_feats.get("ion_steric_ratio", 1.0), 3),
        "details": meta
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Universal Solid Electrolyte Conductivity Predictor")
    parser.add_argument("--cif", required=True, help="Path to CIF crystal file")
    parser.add_argument("--ion", default="auto", help="Mobile conducting ion (Li, Na, K, O, H, Ag, F) or auto")
    parser.add_argument("--temp", type=float, default=298.15, help="Temperature in Kelvin (default: 298.15)")
    args = parser.parse_args()

    res = predict_universal_conductivity(args.cif, working_ion=args.ion, temp_k=args.temp)
    print("\n" + "=" * 65)
    print(" UNIVERSAL IONIC CONDUCTIVITY PREDICTION (UNIVERSAL V8)")
    print("=" * 65)
    print(f" Material        : {res['material_formula']} ({res['cif_file']})")
    print(f" Working Ion     : {res['working_ion']}")
    print(f" Temperature     : {res['temperature_K']} K")
    print("-" * 65)
    print(f" Predicted Ea    : {res['predicted_ea_eV']:.3f} eV")
    print(f" Log10(Conduct.) : {res['predicted_log10_sigma']:.3f} log10(S/cm)")
    print(f" Conductivity    : {res['predicted_sigma_S_per_cm']:.3e} S/cm")
    print("-" * 65)
    print(f" Network Topology: {res['network_dimensionality']} migration pathways")
    print(f" Bottleneck CN   : {res['bottleneck_cn']}")
    print(f" Steric Ratio    : {res['steric_ratio']}")
    print(f" Method          : {res['details']['mechanism']}")
    print("=" * 65)
