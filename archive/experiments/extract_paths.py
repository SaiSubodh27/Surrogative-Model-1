import json, re

nb_path = r"notebook_models\Model_B_MultiProperty_Predictor.ipynb"
nb = json.load(open(nb_path, encoding='utf-8'))

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell.get('source', []))
        # Look for paths like something.csv, something.pkl, something.cif, etc
        paths = re.findall(r"['\"]([a-zA-Z0-9_/\.\\\-]+\.(?:csv|pkl|cif|json|h5))['\"]", source)
        if paths:
            print(f"Found paths in cell: {paths}")
        
        # Also look for things like pd.read_csv('...') or joblib.load('...')
        explicit_paths = re.findall(r"(?:pd\.read_csv|joblib\.load|joblib\.dump|to_csv|Path)\(['\"]([^'\"]+)['\"]\)", source)
        if explicit_paths:
            print(f"Found explicit paths in cell: {explicit_paths}")
