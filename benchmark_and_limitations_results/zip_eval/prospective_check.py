import sys
sys.path.append('benchmark_and_limitations_results/zip_eval')
import pandas as pd, numpy as np
from test_litb import predict_v4

# Recent literature solid electrolytes (post-2019/2020)
# Formula, Family, Mobile Ion, Reference, Measured Sigma S/cm, Measured log10
prospective_data = [
    ("Li5.5PS4.5Cl1.5", "Sulfide Argyrodite", "Li", "Adeli et al., Angew. Chem. (2019)", 7.0e-3, -2.155),
    ("Li3InCl6", "Halide", "Li", "Li et al., Adv. Energy Mater. (2020)", 1.4e-3, -2.854),
    ("Li3YCl6", "Halide", "Li", "Asano et al., Adv. Mater. (2018)", 5.1e-4, -3.292),
    ("Li3YBr6", "Halide", "Li", "Asano et al., Adv. Mater. (2018)", 1.7e-3, -2.770),
    ("Li2ZrCl6", "Halide", "Li", "Kwiatkowski et al. (2020)", 8.1e-4, -3.092),
    ("Na3.4Zr1.9Zn0.1Si2PO12", "NASICON", "Na", "Dai et al., Energy Storage Mater. (2021)", 5.2e-3, -2.284),
    ("Li6La3Zr1.5W0.5O12", "Garnet", "Li", "Wang et al., J. Power Sources (2020)", 3.2e-4, -3.495),
]

formulas = [d[0] for d in prospective_data]
ions = [d[2] for d in prospective_data]

log_preds, sigmas, ea_preds, _ = predict_v4(formulas, ions)

print("\n=== PROSPECTIVE CHECK (Recent Literature Compositions) ===")
for d, lp, sp, ea in zip(prospective_data, log_preds, sigmas, ea_preds):
    err = abs(lp - d[5])
    print(f"{d[0]:24s} | True: {d[5]:.3f} ({d[4]:.2e}) | Pred: {lp:.3f} ({sp:.2e}) | Ea: {ea:.3f} eV | Err: {err:.3f} log | Ref: {d[3]}")
