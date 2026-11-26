"""
IonCast S1 Triage Engine (Flow 10 Stage 1)
=========================================
Performs automated pre-flight triage on input CIF crystal structures:
1. Detects partial site occupancies / disorder.
2. Evaluates oxidation state assignments and charge balance.
3. Flags rare-earth / actinide elements lacking empirical BVSE calibration (e.g. Tb, Dy, Ho).
4. Routes candidate structures:
   - FAST-TRACK: Standard ML Surrogate Inference
   - ROUTE TO ENUMERATION: Disordered structures needing vacancy supercell analysis
   - ROUTE TO AIMD / DFT: Heavy 4f elements or uncertain physics (Avoids False "Insulator" label)
"""

import os
import sys
import argparse
from typing import Dict, Any, List
from pymatgen.core import Structure, Element
from pymatgen.analysis.bond_valence import BVAnalyzer

UNSUPPORTED_BVSE_ELEMENTS = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"
}

def triage_cif(cif_path: str) -> Dict[str, Any]:
    if not os.path.exists(cif_path):
        return {"status": "ERROR", "message": f"File not found: {cif_path}"}
    
    try:
        struct = Structure.from_file(cif_path)
    except Exception as e:
        return {"status": "ERROR", "message": f"Failed to parse CIF: {e}"}
    
    formula = struct.composition.reduced_formula
    elements = [el.symbol for el in struct.composition.elements]
    
    # 1. Check for Lithium presence
    if "Li" not in elements:
        return {
            "status": "REJECT",
            "reason": "No Lithium present in structure",
            "formula": formula,
            "routing": "REJECT"
        }
    
    # 2. Check for partial occupancies (Disorder)
    is_ordered = struct.is_ordered
    disordered_sites = []
    if not is_ordered:
        for idx, site in enumerate(struct):
            if not site.is_ordered:
                disordered_sites.append((idx, site.species_string))
    
    # 3. Check for unsupported / 4f Lanthanide / Actinide elements
    unsupported_present = [el for el in elements if el in UNSUPPORTED_BVSE_ELEMENTS]
    
    # 4. Attempt Oxidation State Assignment
    bva = BVAnalyzer()
    ox_states_valid = True
    ox_error = None
    try:
        valences = bva.get_valences(struct)
    except Exception as e:
        ox_states_valid = False
        ox_error = str(e)
        
    # 5. Mobile Li Carrier Estimation
    li_sites = [site for site in struct if any(sp.symbol == "Li" for sp in site.species.elements)]
    total_li_count = sum(site.species.get(Element("Li"), 0.0) for site in struct)
    cell_volume = struct.volume
    li_density = total_li_count / cell_volume  # Li per Å³
    
    # Routing decision
    routing_flags = []
    if unsupported_present:
        routing = "ROUTE_TO_AIMD_DFT"
        decision = "FLAGGED: Contains f-electron / rare-earth elements without complete BVSE calibration."
        routing_flags.append(f"Contains {unsupported_present}")
    elif not is_ordered:
        routing = "ROUTE_TO_SUPERCELL_ENUMERATION"
        decision = "DISORDERED: Site disorder detected. Must enumerate ordered configurations before screening."
        routing_flags.append(f"{len(disordered_sites)} disordered sites")
    elif not ox_states_valid:
        routing = "ROUTE_TO_AIMD_DFT"
        decision = f"OXIDATION_UNCERTAIN: Formal valences could not be assigned ({ox_error})."
        routing_flags.append("Oxidation state ambiguity")
    else:
        routing = "READY_FOR_SURROGATE"
        decision = "PASSED: Structure is ordered, validated, and ready for IonCast ML Surrogate."
        
    return {
        "status": "SUCCESS",
        "formula": formula,
        "elements": elements,
        "is_ordered": is_ordered,
        "disordered_sites_count": len(disordered_sites),
        "unsupported_elements": unsupported_present,
        "ox_states_valid": ox_states_valid,
        "total_li_count": round(total_li_count, 3),
        "cell_volume_A3": round(cell_volume, 2),
        "li_carrier_density_per_A3": round(li_density, 5),
        "routing": routing,
        "decision": decision
    }

def print_triage_report(report: Dict[str, Any], filepath: str):
    print("=" * 60)
    print(f"🔬 IonCast Triage Report: {os.path.basename(filepath)}")
    print("=" * 60)
    print(f"Formula:                 {report.get('formula')}")
    print(f"Ordered Structure:       {report.get('is_ordered')}")
    print(f"Disordered Sites:        {report.get('disordered_sites_count')}")
    print(f"Unsupported 4f Elements: {report.get('unsupported_elements')}")
    print(f"Oxidation State Valid:   {report.get('ox_states_valid')}")
    print(f"Li Carrier Density:      {report.get('li_carrier_density_per_A3')} Li/Å³")
    print("-" * 60)
    print(f"🎯 Recommended Routing:  {report.get('routing')}")
    print(f"📝 Evaluation Details:   {report.get('decision')}")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IonCast S1 Triage Engine")
    parser.add_argument("cif_path", type=str, help="Path to input CIF file or folder")
    args = parser.parse_args()
    
    if os.path.isdir(args.cif_path):
        cifs = [os.path.join(args.cif_path, f) for f in os.listdir(args.cif_path) if f.endswith(('.cif', '.CIF'))]
        print(f"Found {len(cifs)} CIF files to triage in {args.cif_path}\n")
        for c in cifs:
            res = triage_cif(c)
            print(f"[{res.get('routing', 'ERROR'):<28}] {os.path.basename(c):<35} -> {res.get('formula', 'Unknown')}")
    else:
        res = triage_cif(args.cif_path)
        print_triage_report(res, args.cif_path)
