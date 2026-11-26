"""
Fix surrogate_model_v5_fixed _final.ipynb:
  1. Correct CIF_DIR path to ../cif_files (extracted from lithium_cifs_9956.zip)
  2. Insert missing CIF-loading cell (defines `structs` dict) before Cell 2
  3. Remove duplicate df_raw load in old Cell 3 (now Cell 4)
"""
import json, pathlib, copy

NB_PATH = pathlib.Path(
    r"C:\Users\saisu\OneDrive\Desktop\Surroggative modesl"
    r"\notebook_models\surrogate_model_v5_fixed _final.ipynb"
)

nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
cells = nb["cells"]

# ── 1. Fix CIF_DIR in Cell 1 (index 1, the imports cell) ──────────────────────
cfg_cell = cells[1]
src = cfg_cell["source"]
fixed_src = []
for line in src:
    if "CIF_DIR" in line and "_Archive_Old_Files" in line:
        line = "CIF_DIR  = Path('../cif_files')   # extracted from lithium_cifs_9956.zip\n"
    fixed_src.append(line)
cfg_cell["source"] = fixed_src
print("✅ Fixed CIF_DIR in Cell 1")

# ── 2. Insert new 'structs loading' cell after Cell 1 ─────────────────────────
new_cell_source = [
    "# ════════════════════════════════════════════════════════════\n",
    "# CELL 1.5 — Load CSV + CIF Structures into `structs`\n",
    "# This cell was missing — it defines df_raw and structs\n",
    "# which are required by all subsequent cells.\n",
    "# ════════════════════════════════════════════════════════════\n",
    "from tqdm.auto import tqdm\n",
    "from pymatgen.core import Structure\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "# ── Load raw dataset ──────────────────────────────────────────\n",
    "df_raw = pd.read_csv(CSV_PATH)\n",
    "print(f'📄 CSV loaded : {df_raw.shape[0]:,} materials × {df_raw.shape[1]} columns')\n",
    "print(f'   material_id sample: {list(df_raw[\"material_id\"][:3])}')\n",
    "\n",
    "# ── Load CIF structures from CIF_DIR ─────────────────────────\n",
    "structs     = {}\n",
    "failed_cifs = []\n",
    "\n",
    "if not CIF_DIR.exists():\n",
    "    print(f'❌ CIF_DIR does not exist: {CIF_DIR.resolve()}')\n",
    "    print('   Run the extraction step first.')\n",
    "else:\n",
    "    for mid in tqdm(df_raw['material_id'], desc='Loading CIFs', ncols=80):\n",
    "        cif_path = CIF_DIR / f'{mid}.cif'\n",
    "        if cif_path.exists():\n",
    "            try:\n",
    "                structs[mid] = Structure.from_file(str(cif_path))\n",
    "            except Exception as e:\n",
    "                failed_cifs.append((mid, str(e)))\n",
    "        else:\n",
    "            failed_cifs.append((mid, 'file not found'))\n",
    "\n",
    "print(f'\\n✅ Loaded {len(structs):,} structures  ({len(failed_cifs)} failed)')\n",
    "if failed_cifs:\n",
    "    print(f'   First failures: {failed_cifs[:3]}')\n",
]

new_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": new_cell_source,
}

# Insert after Cell 1 (index 1) → becomes index 2
cells.insert(2, new_cell)
print(f"✅ Inserted CIF-loading cell at index 2  (total cells now: {len(cells)})")

# ── 3. Fix old Cell 3 (now Cell 4, index 4): remove duplicate df_raw load ─────
# Old Cell 3 starts with `df_raw = pd.read_csv(CSV_PATH)` — no longer needed
old_cell3 = cells[4]   # after insert: markdown=0, cfg=1, new=2, cif_v1=3, load_csvs=4
if any("df_raw = pd.read_csv" in line for line in old_cell3.get("source", [])):
    fixed = [
        line for line in old_cell3["source"]
        if "df_raw = pd.read_csv" not in line
    ]
    old_cell3["source"] = fixed
    print("✅ Removed duplicate df_raw load from Cell 4 (load-CSVs cell)")
else:
    print("ℹ️  No duplicate df_raw load found in Cell 4 — skipped")

# ── 4. Clear stale widget output from the old Cell 2 (now Cell 3) ─────────────
old_cif_cell = cells[3]
old_cif_cell["outputs"] = []
old_cif_cell["execution_count"] = None
print("✅ Cleared stale outputs from cif_v1 extraction cell")

# ── Write back ────────────────────────────────────────────────────────────────
NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"\n✅ Notebook saved: {NB_PATH.name}")
print(f"   Total cells: {len(cells)}")
print("\nFix summary:")
print("  • CIF_DIR  → ../cif_files  (extracted 9956 CIFs)")
print("  • New Cell 1.5 inserts `structs` loader (was completely missing)")
print("  • Duplicate df_raw load removed from load-CSVs cell")
print("  • Stale cif_v1 widget output cleared")
print("\nNow open the notebook, restart the kernel, and run all cells in order.")
