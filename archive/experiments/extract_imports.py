import json
import re

nb_path = "notebook_models/Model_B_MultiProperty_Predictor.ipynb"
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

imports = set()
for cell in nb.get('cells', []):
    if cell['cell_type'] == 'code':
        source = "".join(cell.get('source', []))
        for line in source.split('\n'):
            line = line.strip()
            if line.startswith('import ') or line.startswith('from '):
                imports.add(line.split(' ')[1].split('.')[0])

print("Detected imports:")
for imp in sorted(list(imports)):
    print(imp)
