#!/usr/bin/env python3
from extract_universal_features import extract_universal_features
from pathlib import Path

test_cifs = [
    ('benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/LGPS.cif', 'Li'),
    ('benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/c_Na3PS4.cif', 'Na'),
    ('benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/CeO2_(Ceria).cif', 'O'),
    ('benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/AgI.cif', 'Ag'),
    ('benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/BZY_10.cif', 'auto')
]

print("-" * 80)
print(f"{'Material':15s} | {'Ion':4s} | {'Radius':8s} | {'Valence':7s} | {'CN_min':6s} | {'Dim':5s} | {'Steric Ratio':12s}")
print("-" * 80)

for p, ion in test_cifs:
    path = Path(p)
    if path.exists():
        res = extract_universal_features(str(path), working_ion=ion)
        mat_id = res['material_id']
        w_ion = res['working_ion']
        rad = f"{res.get('ion_radius_shannon', 0.0):.2f} A"
        val = f"{res.get('ion_valence', 0.0):+.1f}"
        cn_min = str(res.get('ion_cn_min', 'N/A'))
        dim = f"{int(res.get('ion_dim', 0))}D"
        steric = f"{res.get('ion_steric_ratio', 0.0):.3f}"
        print(f"{mat_id:15s} | {w_ion:4s} | {rad:8s} | {val:7s} | {cn_min:6s} | {dim:5s} | {steric:12s}")
    else:
        print(f"{p} NOT FOUND")
print("-" * 80)
