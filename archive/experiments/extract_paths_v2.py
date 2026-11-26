import json, re

nb_path = r"notebook_models\Model_B_MultiProperty_Predictor.ipynb"
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print("Paths found in Model_B_MultiProperty_Predictor.ipynb:")
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = "".join(cell.get('source', []))
        
        # Look for typical path strings
        paths = re.findall(r"['\"]([A-Za-z0-9_/\.\\\-]+\.(?:csv|pkl|cif|json|h5|npy|npz))['\"]", source)
        if paths:
            print(f"Cell {i} (extensions): {paths}")
            
        explicit = re.findall(r"(?:read_csv|read_excel|joblib\.load|joblib\.dump|to_csv|Path|open)\(['\"]([^'\"]+)['\"]\)", source)
        if explicit:
            print(f"Cell {i} (explicit): {explicit}")
