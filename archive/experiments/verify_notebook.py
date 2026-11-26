import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = r"C:\Users\saisu\OneDrive\Desktop\Surroggative modesl\notebook_models\surrogate_model_v5_fixed _final.ipynb"
nb = json.loads(open(nb_path, encoding='utf-8').read())

print(f"Notebook format: {nb['nbformat']}.{nb['nbformat_minor']}")
print(f"Kernel: {nb['metadata']['kernelspec']['display_name']}")
print(f"Total cells: {len(nb['cells'])}")
print()
print("Cell structure:")
print("-" * 70)
for i, cell in enumerate(nb['cells']):
    ctype = cell['cell_type']
    src_lines = cell.get('source', [])
    first_line = (src_lines[0] if src_lines else '(empty)').strip()[:60]
    # Get a comment or heading
    label = ''
    for line in src_lines:
        line = line.strip()
        if line.startswith('#') and 'CELL' in line.upper():
            label = line.replace('#','').strip()
            break
        elif line.startswith('#') or line.startswith('"#'):
            label = line.replace('#','').strip()
            break
    exec_count = cell.get('execution_count', '?')
    n_out = len(cell.get('outputs', []))
    print(f"  [{i:2d}] {ctype:6s}  exec={str(exec_count):4s}  out={n_out}  {label[:55]}")

print()
# Verify key things
cells = nb['cells']
print("Verification checks:")

# 1. CIF_DIR in cell 1
cfg_src = ''.join(cells[1].get('source', []))
if '../cif_files' in cfg_src and '_Archive_Old_Files' not in cfg_src:
    print("  [OK] CIF_DIR correctly points to ../cif_files")
else:
    print("  [FAIL] CIF_DIR not fixed!")

# 2. structs loader exists
cell2_src = ''.join(cells[2].get('source', []))
if 'structs' in cell2_src and 'Structure.from_file' in cell2_src:
    print("  [OK] CIF structs loading cell present (Cell 2)")
else:
    print("  [FAIL] Missing structs loading cell!")

# 3. Old cif_v1 cell has no stale outputs
cell3_out = cells[3].get('outputs', [])
if not cell3_out:
    print("  [OK] cif_v1 cell outputs cleared (no stale widget)")
else:
    print(f"  [WARN] cif_v1 cell still has {len(cell3_out)} outputs")

# 4. No duplicate df_raw load in Cell 4
cell4_src = ''.join(cells[4].get('source', []))
if 'df_raw = pd.read_csv' not in cell4_src:
    print("  [OK] No duplicate df_raw load in load-CSVs cell")
else:
    print("  [WARN] Duplicate df_raw load still in Cell 4")

print()
print("Notebook is ready. Restart kernel and run all cells in order.")
