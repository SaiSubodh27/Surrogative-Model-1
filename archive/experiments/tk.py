import sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path('_Archive_Old_Files/Matterverse')))
try:
    from feature_pipeline import extract_all_features_from_cif
    f = extract_all_features_from_cif('target_material.cif')
    print('Extracted', len(f), 'keys.')
    print('Formula:', f.get('formula'))
except Exception as e:
    traceback.print_exc()
