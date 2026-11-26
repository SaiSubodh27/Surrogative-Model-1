import pandas as pd, json, sys
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('datasets/lithium_dataset_full_cleaned.csv')
print('All columns:')
print(list(df.columns))
print()

# Columns needed by Cell 4 (build feature matrix)
needed = [
    'K_GPa','G_GPa','n_atoms','volume','density',
    'energy_eV','energy_per_atom_eV','energy_above_hull',
    'formation_energy_per_atom','band_gap','formula_pretty',
    'material_id','min_barrier','log10_conductivity_300K',
]
print('Column check (for Cell 4):')
missing = []
for col in needed:
    if col in df.columns:
        print(f'  OK       {col}  ({df[col].dtype})')
    else:
        print(f'  MISSING  {col}')
        missing.append(col)

print()
if missing:
    print(f'WARNING: {len(missing)} columns are MISSING from the CSV:')
    print(f'  {missing}')
else:
    print('All required columns are present!')

# Also check the output_v5 directory
import pathlib
out_v5 = pathlib.Path('notebook_models/output_v5')
print()
print(f'output_v5 exists: {out_v5.exists()}')
if out_v5.exists():
    files = list(out_v5.iterdir())
    print(f'  Files: {[f.name for f in files]}')

# Check cif_files dir
cif_dir = pathlib.Path('cif_files')
cifs = list(cif_dir.glob('*.cif'))
print()
print(f'cif_files dir: {len(cifs)} CIF files found')
if cifs:
    print(f'  Sample: {[f.name for f in cifs[:3]]}')

# Check if mp-IDs in dataset match CIF files
sample_ids = list(df['material_id'][:5])
print()
print('CIF file match check (first 5):')
for mid in sample_ids:
    p = cif_dir / f'{mid}.cif'
    print(f'  {mid}.cif: {"FOUND" if p.exists() else "NOT FOUND"}')
