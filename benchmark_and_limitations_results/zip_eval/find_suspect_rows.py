import pandas as pd
import numpy as np

df = pd.read_csv('benchmark_and_limitations_results/zip_eval/materialformula_LiNa_afterSD.csv')

# 1. Rows at 25 mS/cm or higher (log10 >= -1.602)
high_25 = df[df['log_new_value'] >= -1.602].copy()
print(f'=== ROWS AT 25 mS/cm OR HIGHER (N = {len(high_25)}) ===')
for idx, r in high_25.iterrows():
    sig = 10.0 ** r['log_new_value']
    print(f"Index {idx}: {r['material_formula']} | log = {r['log_new_value']:.4f} | sigma = {sig:.4f} S/cm ({sig*1000:.1f} mS/cm)")

# 2. Li-Fe-Si-O rows
fe_si = df[df['material_formula'].str.contains('Fe') & df['material_formula'].str.contains('Si') & df['material_formula'].str.contains('O')]
print(f'\n=== Li-Fe-Si-O ROWS (N = {len(fe_si)}) ===')
for idx, r in fe_si.iterrows():
    sig = 10.0 ** r['log_new_value']
    print(f"Index {idx}: {r['material_formula']} | log = {r['log_new_value']:.4f} | sigma = {sig:.4e} S/cm")

# 3. Row 38
print(f'\n=== ROW 38 ===')
sig38 = 10.0 ** df.iloc[38]['log_new_value']
print(f"Index 38: {df.iloc[38]['material_formula']} | log = {df.iloc[38]['log_new_value']:.4f} | sigma = {sig38:.4f} S/cm")

# 4. Removed Zr/Nb rows
zr_nb = df[df['material_formula'].str.contains('Zr') & df['material_formula'].str.contains('Nb') & (df['log_new_value'] > -1.0)]
print(f'\n=== REMOVED Zr/Nb ROWS (N = {len(zr_nb)}) ===')
for idx, r in zr_nb.iterrows():
    sig = 10.0 ** r['log_new_value']
    print(f"Index {idx}: {r['material_formula']} | log = {r['log_new_value']:.4f} | sigma = {sig:.4f} S/cm")
