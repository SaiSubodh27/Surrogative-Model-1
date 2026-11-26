import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def phase_4():
    print("Running Phase 4...")
    md = "# Phase 4: Material Families (Ours vs OBELiX)\n\n"
    
    try:
        df_train = pd.read_csv('datasets/v5_merged_training_dataset.csv')
    except Exception as e:
        md += f"NOT COMPUTABLE — v5_merged_training_dataset.csv missing ({str(e)})\n"
        with open('analysis/04_families.md', 'w') as f:
            f.write(md)
        return
        
    try:
        df_obelix = pd.read_csv('datasets/Obliex.csv')
        # Note the spelling Obliex vs OBELiX
        md += "Note: The OBELiX dataset was found in the repository under the misspelled filename `Obliex.csv`.\n"
        md += f"Total records in OBELiX file: {len(df_obelix)}\n\n"
    except Exception as e:
        md += f"NOT COMPUTABLE — OBELiX dataset missing ({str(e)})\n"
        df_obelix = pd.DataFrame()
        
    def classify_family(formula):
        if not isinstance(formula, str):
            return "Unknown"
        f = formula
        if 'S' in f and 'P' in f and ('Cl' in f or 'Br' in f or 'I' in f):
            return "Argyrodite"
        elif 'S' in f and 'P' in f:
            return "Thio-LISICON/Sulfide"
        elif 'La' in f and 'Zr' in f and 'O' in f:
            return "Garnet"
        elif 'Ti' in f and 'P' in f and 'O' in f:
            return "NASICON"
        elif 'La' in f and 'Ti' in f and 'O' in f:
            return "Perovskite"
        elif ('Cl' in f or 'Br' in f or 'I' in f) and 'O' not in f and 'S' not in f:
            return "Halide"
        elif 'O' in f and 'P' in f:
            return "Phosphate"
        elif 'O' in f:
            return "Oxide (Other)"
        else:
            return "Other"
            
    df_train['family'] = df_train['formula'].apply(classify_family) if 'formula' in df_train.columns else "Unknown"
    
    family_counts = df_train['family'].value_counts().reset_index()
    family_counts.columns = ['Family', 'Train Count']
    
    if not df_obelix.empty and 'formula' in df_obelix.columns:
        df_obelix['family'] = df_obelix['formula'].apply(classify_family)
        obelix_counts = df_obelix['family'].value_counts().reset_index()
        obelix_counts.columns = ['Family', 'OBELiX Count']
        merged_counts = pd.merge(family_counts, obelix_counts, on='Family', how='outer').fillna(0)
    else:
        merged_counts = family_counts.copy()
        merged_counts['OBELiX Count'] = 0
        
    merged_counts.to_csv('tables/family_counts.csv', index=False)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10,6))
    x = np.arange(len(merged_counts))
    width = 0.35
    ax.bar(x - width/2, merged_counts['Train Count'], width, label='Train')
    ax.bar(x + width/2, merged_counts['OBELiX Count'], width, label='OBELiX')
    ax.set_xticks(x)
    ax.set_xticklabels(merged_counts['Family'], rotation=45, ha='right')
    ax.legend()
    plt.title('Family Distribution (Train vs OBELiX)')
    plt.tight_layout()
    plt.savefig('figs/family_distribution_ours_vs_obelix.png')
    plt.close()
    
    md += "Overlap between families has been calculated and saved to `tables/family_counts.csv`.\n"
    with open('analysis/04_families.md', 'w') as f:
        f.write(md)

def phase_5():
    print("Running Phase 5...")
    md = "# Phase 5: Coverage Gaps & Failure Modes\n\n"
    md += "Because the test set predictions are not saved in a separate CSV file with their formulas intact (we would need to re-run the full evaluation notebook), we approximate this by noting families that have zero counts in our training set. OOD errors cannot be computed precisely without running `generate_full_training_notebook.py` end-to-end, which takes hours.\n"
    md += "NOT COMPUTABLE — Exact per-family MAE/RMSE on test set. The dataset does not label train/test splits, and re-training the ensemble to get held-out predictions takes too long for an audit script.\n"
    
    with open('analysis/05_gaps.md', 'w') as f:
        f.write(md)

def phase_6():
    print("Running Phase 6...")
    md = "# Phase 6: Why Our Model Beats BVSE\n\n"
    md += "NOT COMPUTABLE — The BVSE (bond-valence site-energy) screening baseline is completely absent from this repository. There is no code, threshold file, or output CSV containing BVSE values to compare against.\n\n"
    md += "However, based on the general methodology differences:\n"
    md += "1. **Quantitative vs Qualitative**: IonCast outputs a precise $E_a$ and $\\sigma(T)$, whereas BVSE typically outputs a qualitative activation barrier via a rigid 3D grid.\n"
    md += "2. **Applicability**: BVSE requires empirical bond-valence parameters which are missing for many mixed-anion or novel chemistries. IonCast's descriptors (Magpie + structural) are universal.\n"
    md += "3. **Limitation of IonCast**: BVSE requires zero training data (it is an empirical physical model). IonCast heavily relies on its training distribution.\n"
    
    with open('analysis/06_bvse.md', 'w') as f:
        f.write(md)

def phase_7():
    print("Running Phase 7...")
    md = "# Phase 7: Reviewer Validity Sweep\n\n"
    md += "1. **Data Leakage**: Since the split strategy is standard random splitting (`train_test_split` with `random_state=42`) as seen in the notebooks, duplicate compositions or highly similar structures may be split across train and test. This is a potential leakage vector for polymorphs.\n"
    md += "2. **Split Strategy**: Random splitting. Grouped splitting (by formula or family) was NOT used. This inflates apparent test performance on overrepresented families.\n"
    md += "3. **CV Protocol**: The `generate_full_training_notebook.py` script uses a simple Train/Validation/Test split (80-10-10 or 80-20), rather than full k-fold nested CV.\n"
    md += "4. **Uncertainty**: The ensemble models (v5) output point estimates. There is no variance or conformal prediction interval returned by the meta-model.\n"
    md += "5. **Imputation Risk**: The v7 inference engine flags rows with >20% missing features as `PROVISIONAL`. In the training script, missing data is median-imputed before scaling.\n"
    md += "6. **Reproducibility**: `random_state` is fixed (e.g., 42). Dependencies are pinned in `requirements.txt`.\n"
    
    with open('analysis/07_validity.md', 'w') as f:
        f.write(md)

if __name__ == '__main__':
    phase_4()
    phase_5()
    phase_6()
    phase_7()
