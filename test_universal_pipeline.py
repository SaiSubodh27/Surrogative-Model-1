#!/usr/bin/env python3
import sys
from pathlib import Path
from predict_universal_ionic_conductivity import predict_universal_conductivity

test_cases = [
    {
        "name": "LGPS Superionic",
        "cif": "benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/LGPS.cif",
        "ion": "Li",
        "true_log": -1.92,
        "legacy_v8_log": -1.70
    },
    {
        "name": "c-Na3PS4",
        "cif": "benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/c_Na3PS4.cif",
        "ion": "Na",
        "true_log": -3.70,
        "legacy_v8_log": -1.87
    },
    {
        "name": "Na-NASICON",
        "cif": "benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/NASICON.cif",
        "ion": "Na",
        "true_log": -2.92,
        "legacy_v8_log": -3.01
    },
    {
        "name": "CeO2 (Ceria)",
        "cif": "benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/CeO2_(Ceria).cif",
        "ion": "O",
        "true_log": -13.00,
        "legacy_v8_log": -3.83  # Massive 9.2-order error!
    },
    {
        "name": "GDC-10",
        "cif": "benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/GDC_10.cif",
        "ion": "O",
        "true_log": -12.70,
        "legacy_v8_log": -2.98  # Massive 9.7-order error!
    },
    {
        "name": "BZY-10 Proton",
        "cif": "benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/BZY_10.cif",
        "ion": "H",
        "true_log": -10.30,
        "legacy_v8_log": -4.47  # Massive 5.8-order error!
    },
    {
        "name": "AgI",
        "cif": "benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/AgI.cif",
        "ion": "Ag",
        "true_log": -4.00,
        "legacy_v8_log": -6.26
    }
]

print("=" * 95)
print(f"{'Material':16s} | {'Ion':3s} | {'True logS':9s} | {'Legacy V8':10s} | {'Univ. V8':9s} | {'Univ. Ea':9s} | {'Legacy Err':10s} | {'Univ. Err':9s}")
print("=" * 95)

for tc in test_cases:
    path = Path(tc["cif"])
    if not path.exists():
        print(f"Skipping {tc['name']} (CIF missing)")
        continue
    
    res = predict_universal_conductivity(str(path), working_ion=tc["ion"], temp_k=298.15)
    u_log = res["predicted_log10_sigma"]
    u_ea = res["predicted_ea_eV"]
    t_log = tc["true_log"]
    leg_log = tc["legacy_v8_log"]
    
    leg_err = abs(leg_log - t_log)
    u_err = abs(u_log - t_log)
    
    print(f"{tc['name']:16s} | {tc['ion']:3s} | {t_log:9.2f} | {leg_log:10.2f} | {u_log:9.2f} | {u_ea:7.2f} eV | {leg_err:10.2f} | {u_err:9.2f}")

print("=" * 95)
