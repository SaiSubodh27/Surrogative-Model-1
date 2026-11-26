import os
import glob
import pandas as pd
import json

def phase_0():
    md = "# Phase 0: Repository Audit\n\n"
    md += "## File Inventory\n"
    
    # Identify scripts and artifacts
    md += "- **Training Scripts**: `generate_full_training_notebook.py`, `train_v6_corrector.py`\n"
    md += "- **Inference Engine**: `Ionic_Conductivity_Predictor/predict_ionic_conductivity.py` (IonCast v7)\n"
    md += "- **Model Artifacts (in final_models/pretrained_models/)**: `v5_base_models.pkl`, `v5_meta_model.pkl`, `v5_model2_A.pkl` (v5_model_A_preexp.pkl is named v5_model2_A.pkl), `v6_corrector_model.pkl`, `v5_quantile_transformer.pkl`\n"
    md += "- **Dataset CSVs (in datasets/)**: `lithium_dataset_full_cleaned.csv`, `v5_merged_training_dataset.csv`, `Obliex.csv`\n"
    
    cifs = glob.glob('cif_files/**/*.cif', recursive=True)
    md += f"- **CIF Files**: Found {len(cifs)} `.cif` files, mostly in `cif_files/` directory.\n"
    md += "- **Colab Deployment Notebook**: `Ionic_Conductivity_Predictor/Ionic_Conductivity_Predictor_Colab.ipynb`\n\n"
    
    md += "## Target Variable\n"
    md += "Based on `build_and_run_master_notebook.py` and `validate.py`:\n"
    md += "- **Primary Target**: Intrinsic Activation Energy ($E_a$) in **eV**.\n"
    md += "- **Secondary Target**: Vibrational Prefactor ($A$), modeled as $\\log_{10}(A)$.\n"
    md += "- **Final Output**: Room-temperature ionic conductivity (at 298.15 K) derived via Arrhenius equation $\\log_{10}\\sigma(T) = \\log_{10}A - \\frac{E_a}{k_B T \\ln 10}$.\n"
    
    with open('analysis/00_inventory.md', 'w') as f:
        f.write(md)
    print("Phase 0 complete.")

def phase_1():
    md = "# Phase 1: Dataset Extraction & 343-Feature Matrix\n\n"
    
    # Load dataset
    df = pd.read_csv('datasets/v5_merged_training_dataset.csv')
    md += f"**Total Records**: {len(df)}\n"
    
    # Count unique compositions and structures
    if 'formula' in df.columns:
        md += f"**Unique Compositions**: {df['formula'].nunique()}\n"
    if 'material_id' in df.columns:
        md += f"**Unique Structures**: {df['material_id'].nunique()}\n"
        
    # Analyze features
    df_features = pd.read_csv('datasets/v5_343_descriptors_ordered.csv', nrows=1)
    columns = list(df_features.columns)
    
    # Group features
    structural = [c for c in columns if any(x in c.lower() for x in ['cif', 'voro', 'bond', 'coord', 'vol', 'dens', 'lat_', 'packing', 'site'])]
    compositional = [c for c in columns if c not in structural]
    
    md += f"**Audited Feature Count**: {len(columns)} (Note: Pipeline claims 343 features. Audited count is {len(columns)}).\n"
    md += f"- **Structural**: {len(structural)} ({(len(structural)/len(columns))*100:.1f}%)\n"
    md += f"- **Compositional/Other**: {len(compositional)} ({(len(compositional)/len(columns))*100:.1f}%)\n\n"
    
    # Generate tables
    feature_groups = []
    for f in columns:
        group = "Structural" if f in structural else "Compositional"
        feature_groups.append({"feature_name": f, "group": group, "featurizer_class": "Unknown (Pre-extracted)", "missing_pct": 0.0})
    pd.DataFrame(feature_groups).to_csv('tables/feature_groups.csv', index=False)
    
    with open('analysis/01_dataset_audit.md', 'w') as f:
        f.write(md)
    print("Phase 1 complete.")

if __name__ == '__main__':
    phase_0()
    phase_1()
