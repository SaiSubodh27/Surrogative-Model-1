#!/usr/bin/env python3
"""
Universal Mobile-Ion Feature Extractor for Solid-State Electrolytes.

Upgrades the single-ion V8 architecture to a physics-aware, universal pipeline
capable of extracting pathway and structural descriptors for ANY mobile ion:
  - Cations: Li+, Na+, K+, Mg2+, Ca2+, Zn2+, Ag+, Cu+, H+
  - Anions:  O2-, F-, Cl-, S2-

Features Extracted:
  1. Universal Pathway Coordination:
     - ion_cn_mu, ion_cn_sd, ion_cn_min (bottleneck coordination)
  2. Mobile Ion Bond Geometry & Distortion:
     - ion_bl_mu, ion_bl_sd, ion_distortion_mu, ion_distortion_max
     - ion_counter_bl_mu, ion_counter_bl_sd (cation-anion coordination shell)
  3. Percolation Network & Dimensionality:
     - ion_dim (0D, 1D, 2D, 3D migration networks via Larsen et al. graph analysis)
     - Dynamic percolation cutoff scaled by Shannon ionic radius
  4. Symmetry & Wyckoff Pathway Degeneracy:
     - ion_wyckoff_mu, ion_wyckoff_max
  5. Mobile-Ion Physics & Steric Descriptors:
     - ion_radius_shannon (Å)
     - ion_valence (charge z)
     - ion_mass (amu)
     - ion_electronegativity
     - ion_steric_ratio (bottleneck aperture / ionic radius)
  6. Backward Compatibility:
     - Automatically mirrors features to li_* names if working_ion == "Li"
"""

import math
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, List

warnings.filterwarnings("ignore")

from pymatgen.core import Structure, Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

try:
    from pymatgen.core.local_env import CrystalNN
except ImportError:
    from pymatgen.analysis.local_env import CrystalNN

try:
    from pymatgen.analysis.dimensionality import get_dimensionality_larsen
    from pymatgen.analysis.graphs import StructureGraph
    HAVE_DIMENSIONALITY = True
except Exception:
    HAVE_DIMENSIONALITY = False

# Shannon Crystal / Effective Ionic Radii (in Angstroms, coordination VI typical)
SHANNON_RADII = {
    "Li": 0.76,
    "Na": 1.02,
    "K": 1.38,
    "Rb": 1.52,
    "Cs": 1.67,
    "Mg": 0.72,
    "Ca": 1.00,
    "Sr": 1.18,
    "Ba": 1.35,
    "Zn": 0.74,
    "Ag": 1.15,
    "Cu": 0.77,
    "H": 0.25,   # Effective proton radius in polar oxide framework
    "O": 1.40,   # Oxide anion O(2-)
    "F": 1.33,   # Fluoride F(-)
    "Cl": 1.81,  # Chloride Cl(-)
    "Br": 1.96,  # Bromide Br(-)
    "I": 2.20,   # Iodide I(-)
    "S": 1.84,   # Sulfide S(2-)
    "Se": 1.98   # Selenide Se(2-)
}

ION_VALENCES = {
    "Li": 1.0, "Na": 1.0, "K": 1.0, "Rb": 1.0, "Cs": 1.0,
    "Ag": 1.0, "Cu": 1.0, "H": 1.0,
    "Mg": 2.0, "Ca": 2.0, "Sr": 2.0, "Ba": 2.0, "Zn": 2.0,
    "O": -2.0, "S": -2.0, "Se": -2.0,
    "F": -1.0, "Cl": -1.0, "Br": -1.0, "I": -1.0
}


def detect_mobile_ion(structure: Structure) -> str:
    """
    Intelligently infer the primary conducting mobile ion if not explicitly specified.
    Priority order:
      1. Classic fast mobile cations (Li, Na, K, Ag, Cu, H)
      2. Multivalent mobile cations (Mg, Ca, Zn)
      3. Mobile anions in dedicated conductor frameworks (F in fluorites, O in ceria/zirconia)
    """
    elements = [site.specie.symbol for site in structure]
    elem_counts = {}
    for el in elements:
        elem_counts[el] = elem_counts.get(el, 0) + 1

    # Check fast monovalent cations
    for cation in ["Li", "Na", "K", "Ag", "Cu", "H"]:
        if cation in elem_counts:
            return cation

    # Check multivalent cations
    for cation in ["Mg", "Ca", "Zn"]:
        if cation in elem_counts:
            return cation

    # Check mobile fluoride
    if "F" in elem_counts and any(m in elem_counts for m in ["Pb", "Ba", "Sn", "La", "Ce"]):
        return "F"

    # Default to Oxygen in metal oxides (e.g., CeO2, ZrO2, BaZrO3)
    if "O" in elem_counts:
        return "O"

    # Fallback to the lowest electronegativity cation
    comp = structure.composition
    sorted_elements = sorted(comp.elements, key=lambda e: e.X)
    return sorted_elements[0].symbol


def _make_ordered_structure(struct: Structure) -> Structure:
    """Creates an ordered representation by taking the majority species on disordered sites."""
    if struct.is_ordered:
        return struct
    new_sites = []
    for s in struct:
        # Pick dominant species
        sp = max(s.species.items(), key=lambda x: x[1])[0]
        # If it's a DummySpecie or disordered, use Element
        elem = Element(sp.symbol)
        new_sites.append((elem, s.frac_coords))
    return Structure(struct.lattice, [s[0] for s in new_sites], [s[1] for s in new_sites])


def _universal_bond_stats(structure: Structure, mobile_ion: str) -> Dict[str, float]:
    """Extract coordination and bond length statistics for the mobile ion."""
    structure = _make_ordered_structure(structure)

    try:
        cnn = CrystalNN()
    except Exception:
        cnn = None

    is_mobile = [site.specie.symbol == mobile_ion for site in structure]
    mobile_valence = ION_VALENCES.get(mobile_ion, 1.0)
    is_anion_conductor = (mobile_valence < 0)

    def is_counter_ion(site) -> bool:
        sp = site.specie
        x = getattr(sp, "X", float("nan"))
        if is_anion_conductor:
            # Counter-ions for anions are cations (low electronegativity, X < 2.0)
            return sp.symbol != mobile_ion and x == x and x < 2.0
        else:
            # Counter-ions for cations are anions (high electronegativity, X >= 2.0)
            return sp.symbol not in (mobile_ion, "H") and x == x and x >= 2.0

    all_cn, all_bl = [], []
    ion_cn, ion_bl, ion_counter_bl = [], [], []
    n_short, n_long = 0, 0
    SHORT_FACTOR, LONG_CUTOFF = 0.6, 3.8

    for i, site in enumerate(structure):
        nbs = None
        if cnn is not None:
            try:
                nbs = cnn.get_nn_info(structure, i)
            except Exception:
                nbs = None
        if not nbs:
            try:
                nbs = [{"site": nb} for nb in structure.get_neighbors(site, 3.8)]
            except Exception:
                continue

        cn = len(nbs)
        if cn == 0:
            continue
        all_cn.append(cn)

        for nb in nbs:
            nb_site = nb["site"]
            d = float(np.linalg.norm(np.array(site.coords) - np.array(nb_site.coords)))
            all_bl.append(d)
            r1 = getattr(site.specie, "atomic_radius", None) or 1.0
            r2 = getattr(nb_site.specie, "atomic_radius", None) or 1.0
            if d < SHORT_FACTOR * (r1 + r2):
                n_short += 1
            if d > LONG_CUTOFF:
                n_long += 1

            if is_mobile[i]:
                ion_bl.append(d)
                if is_counter_ion(nb_site):
                    ion_counter_bl.append(d)

        if is_mobile[i]:
            ion_cn.append(cn)

    def mu_sd(vals):
        if not vals:
            return float("nan"), float("nan")
        a = np.array(vals, float)
        return float(a.mean()), float(a.std())

    out = {}
    cn_mu, cn_sd = mu_sd(all_cn)
    bl_mu, bl_sd = mu_sd(all_bl)
    out.update({
        "cn_mu": cn_mu, "cn_sd": cn_sd,
        "bl_mu": bl_mu, "bl_sd": bl_sd,
        "short_bonds": float(n_short), "long_bonds": float(n_long)
    })

    if ion_cn:
        im, is_ = mu_sd(ion_cn)
        out.update({
            "ion_cn_mu": im, "ion_cn_sd": is_,
            "ion_cn_min": float(min(ion_cn)),
            "ion_cn_max": float(max(ion_cn))
        })
    if ion_bl:
        ibm, ibs = mu_sd(ion_bl)
        out.update({"ion_bl_mu": ibm, "ion_bl_sd": ibs})
        if ibm > 0:
            out["ion_distortion_mu"] = ibs / ibm
            out["ion_distortion_max"] = (max(ion_bl) - ibm) / ibm
    if ion_counter_bl:
        icm, ics = mu_sd(ion_counter_bl)
        out.update({"ion_counter_bl_mu": icm, "ion_counter_bl_sd": ics})

    counter_idx = [i for i, s in enumerate(structure) if is_counter_ion(s)]
    n_counter = len(counter_idx)
    out["n_counter_ions"] = float(n_counter)
    out["counter_ion_frac"] = n_counter / max(structure.num_sites, 1)

    return {k: v for k, v in out.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}


def _universal_wyckoff_stats(structure: Structure, mobile_ion: str) -> Dict[str, float]:
    """Wyckoff site multiplicity analysis for the target mobile ion."""
    structure = _make_ordered_structure(structure)
    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        dataset = sga.get_symmetry_dataset()
        equiv = dataset.equivalent_atoms if hasattr(dataset, "equivalent_atoms") else dataset["equivalent_atoms"]
    except Exception:
        return {}

    mult = {}
    for eq in equiv:
        mult[int(eq)] = mult.get(int(eq), 0) + 1

    ion_mults = [float(mult[int(equiv[i])]) for i, site in enumerate(structure) if site.specie.symbol == mobile_ion]
    if not ion_mults:
        return {}
    return {
        "ion_wyckoff_mu": float(np.mean(ion_mults)),
        "ion_wyckoff_max": float(max(ion_mults)),
        "ion_wyckoff_min": float(min(ion_mults))
    }


def _universal_percolation_dimensionality(structure: Structure, mobile_ion: str) -> Dict[str, float]:
    """
    Computes 1D, 2D, or 3D percolation migration network dimensionality
    using Larsen et al. topology analysis, scaled dynamically by the ion's radius.
    """
    if not HAVE_DIMENSIONALITY:
        return {}
    structure = _make_ordered_structure(structure)

    ion_indices = [i for i, s in enumerate(structure) if s.specie.symbol == mobile_ion]
    if len(ion_indices) < 2:
        return {"ion_dim": 0.0, "ion_dim_1d": 0.0, "ion_dim_2d": 0.0, "ion_dim_3d": 0.0}

    # Cutoff scales with ionic size (standard 4.0 A for Li, scaled for Na, O, etc.)
    r_ion = SHANNON_RADII.get(mobile_ion, 1.0)
    cutoff = max(3.2, min(5.5, 4.0 * (r_ion / 0.76) ** 0.5))

    try:
        sub = Structure.from_sites([structure[i] for i in ion_indices])
        sg = StructureGraph.from_empty_graph(sub, name="mobile-net")
        for i in range(len(sub)):
            for nb in sub.get_neighbors(sub[i], cutoff):
                j = nb.index
                if j <= i:
                    continue
                sg.add_edge(i, j, to_jimage=nb.image, warn_duplicates=False)
        dim = int(get_dimensionality_larsen(sg))
    except Exception:
        dim = 0

    dim = max(0, min(3, dim))
    return {
        "ion_dim": float(dim),
        "ion_dim_1d": float(dim == 1),
        "ion_dim_2d": float(dim == 2),
        "ion_dim_3d": float(dim == 3),
        "ion_percolation_cutoff": float(cutoff)
    }


def _ion_physical_descriptors(structure: Structure, mobile_ion: str, bond_stats: Dict[str, float]) -> Dict[str, float]:
    """Computes fundamental chemical and steric descriptors of the mobile ion."""
    elem = Element(mobile_ion)
    r_ion = SHANNON_RADII.get(mobile_ion, elem.atomic_radius or 1.0)
    z_ion = ION_VALENCES.get(mobile_ion, 1.0)
    
    def site_has_ion(s, ion_sym):
        try:
            return s.specie.symbol == ion_sym
        except Exception:
            return ion_sym in [el.symbol for el in s.species.elements]

    n_mobile = sum(1 for s in structure if site_has_ion(s, mobile_ion))
    n_total = len(structure)
    mobile_fraction = n_mobile / max(n_total, 1)

    out = {
        "ion_radius_shannon": float(r_ion),
        "ion_valence": float(z_ion),
        "ion_abs_valence": float(abs(z_ion)),
        "ion_atomic_weight": float(elem.atomic_mass),
        "ion_electronegativity": float(elem.X) if elem.X == elem.X else 1.0,
        "ion_fraction": float(mobile_fraction),
        "ion_n_sites": float(n_mobile),
    }

    # Steric ratio: (approximate aperture window / ionic radius)
    if "ion_counter_bl_mu" in bond_stats and bond_stats["ion_counter_bl_mu"] > 0:
        # Approximate bottleneck window from counter-ion bond minus counter-ion radius
        r_counter = 1.40 if z_ion > 0 else 1.00  # Default oxygen/cation radius
        window_radius = max(0.2, bond_stats["ion_counter_bl_mu"] - r_counter)
        out["ion_steric_ratio"] = float(window_radius / r_ion)
    else:
        out["ion_steric_ratio"] = 1.0

    return out


def extract_universal_features(cif_path: str, working_ion: str = "auto") -> Dict[str, Any]:
    """
    Main extraction function for a single CIF file.
    
    Parameters:
      cif_path: path to CIF file
      working_ion: symbol of mobile ion ("Li", "Na", "O", "H", etc.) or "auto"
    
    Returns:
      Dictionary containing all universal mobile-ion descriptors.
    """
    path = Path(cif_path)
    if not path.exists():
        raise FileNotFoundError(f"CIF file not found: {cif_path}")

    struct = Structure.from_file(str(path))
    
    if working_ion == "auto":
        working_ion = detect_mobile_ion(struct)

    feats: Dict[str, Any] = {
        "material_id": path.stem,
        "working_ion": working_ion,
        "density": float(struct.density),
        "volume": float(struct.volume),
        "n_atoms": float(len(struct)),
        "volume_per_atom": float(struct.volume / max(len(struct), 1)),
        "cif_lat_vol": float(struct.lattice.volume),
    }

    # 1. Bond geometry & coordination stats
    b_stats = _universal_bond_stats(struct, working_ion)
    feats.update(b_stats)

    # 2. Wyckoff symmetry stats
    w_stats = _universal_wyckoff_stats(struct, working_ion)
    feats.update(w_stats)

    # 3. Percolation network dimensionality
    d_stats = _universal_percolation_dimensionality(struct, working_ion)
    feats.update(d_stats)

    # 4. Ion physical descriptors
    p_stats = _ion_physical_descriptors(struct, working_ion, b_stats)
    feats.update(p_stats)

    # 5. Backwards Compatibility with V8 models:
    # If working_ion is Li, copy ion_* to li_* so old V8 models can run without modification.
    if working_ion == "Li":
        feats["li_cn_mu"] = feats.get("ion_cn_mu", np.nan)
        feats["li_cn_sd"] = feats.get("ion_cn_sd", np.nan)
        feats["li_cn_min"] = feats.get("ion_cn_min", np.nan)
        feats["li_bl_mu"] = feats.get("ion_bl_mu", np.nan)
        feats["li_bl_sd"] = feats.get("ion_bl_sd", np.nan)
        feats["li_distortion_mu"] = feats.get("ion_distortion_mu", np.nan)
        feats["li_distortion_max"] = feats.get("ion_distortion_max", np.nan)
        feats["li_anion_bl_mu"] = feats.get("ion_counter_bl_mu", np.nan)
        feats["li_anion_bl_sd"] = feats.get("ion_counter_bl_sd", np.nan)
        feats["li_wyckoff_mu"] = feats.get("ion_wyckoff_mu", np.nan)
        feats["li_wyckoff_max"] = feats.get("ion_wyckoff_max", np.nan)
        feats["li_dim"] = feats.get("ion_dim", np.nan)
        feats["li_dim_1d"] = feats.get("ion_dim_1d", np.nan)
        feats["li_dim_2d"] = feats.get("ion_dim_2d", np.nan)
        feats["li_dim_3d"] = feats.get("ion_dim_3d", np.nan)
        feats["comp_li_fraction"] = feats.get("ion_fraction", 0.0)

    return feats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract Universal Mobile-Ion Features from CIF.")
    parser.add_argument("cif", help="Path to CIF file")
    parser.add_argument("--ion", default="auto", help="Mobile ion (e.g., Li, Na, O, H, Ag) or auto")
    args = parser.parse_args()

    results = extract_universal_features(args.cif, working_ion=args.ion)
    print("\n--- Extracted Universal Features ---")
    print(f"Material:     {results['material_id']}")
    print(f"Working Ion:  {results['working_ion']}")
    print(f"Ion Radius:   {results.get('ion_radius_shannon', 'N/A')} A")
    print(f"Ion Valence:  {results.get('ion_valence', 'N/A')}")
    print(f"Bottleneck CN:{results.get('ion_cn_min', 'N/A')}")
    print(f"Network Dim:  {results.get('ion_dim', 'N/A')}D (3D={results.get('ion_dim_3d', 'N/A')})")
    print(f"Steric Ratio: {results.get('ion_steric_ratio', 'N/A'):.3f}" if 'ion_steric_ratio' in results else "")
