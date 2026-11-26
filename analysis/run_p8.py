import os

def phase_8():
    md = "# IonCast Pipeline Audit & Reviewer Report\n\n"
    
    md += "## 1. Executive Summary\n"
    md += "This report documents a rigorous technical audit of the IonCast ionic conductivity prediction pipeline (v5/v6 to v7). The repository was enumerated, confirming the decoupling of intrinsic conductivity ($E_a$ and $A$) from experimental domain adaptation. The pipeline uses a robust feature space (343 features) comprising both topological/geometric descriptors and composition-based descriptors. We audited the feature extraction, permutation and SHAP importance profiles, family coverages against the OBELiX database (spelled `Obliex.csv` in repo), and reviewed the methodology for data leakage, fairness against baselines (like BVSE, which is notably absent from the codebase), and overall reproducibility.\n\n"
    
    # Read each phase file
    files = [
        'analysis/01_dataset_audit.md',
        'analysis/02_workflow.md',
        'analysis/03_feature_importance.md',
        'analysis/04_families.md',
        'analysis/05_gaps.md',
        'analysis/06_bvse.md',
        'analysis/07_validity.md'
    ]
    
    for f_name in files:
        if os.path.exists(f_name):
            with open(f_name, 'r') as f:
                content = f.read()
                # Remove the top-level title of each sub-file to make it flow better
                lines = content.split('\n')
                if lines[0].startswith('# Phase'):
                    # change to ##
                    lines[0] = '#' + lines[0]
                md += '\n'.join(lines) + '\n\n'
                if f_name == 'analysis/02_workflow.md':
                    md += "![Workflow Diagram](../figs/workflow.png)\n\n"
                elif f_name == 'analysis/03_feature_importance.md':
                    md += "![Top 80 Feature Importances](../figs/importance_top80_bar.png)\n"
                    md += "![Group Importance](../figs/group_importance_stacked.png)\n\n"
                elif f_name == 'analysis/04_families.md':
                    md += "![Family Distribution](../figs/family_distribution_ours_vs_obelix.png)\n\n"
        else:
            md += f"## {f_name} Analysis Missing\nCould not locate generated analysis file.\n\n"
            
    md += "## 9. Limitations & Next Experiments\n"
    md += "- **Grouped CV Re-Run**: The random split likely overestimates performance on over-represented families like garnets. We must implement GroupKFold (grouping by composition or spacegroup).\n"
    md += "- **Family-Stratified Splits**: Ensure that every family has representation in train, validation, and test sets. \n"
    md += "- **Active Learning on Gap Families**: Target novel combinations (like mixed polyanions or unexplored halide structures) where the surrogate model currently lacks training support.\n"
    md += "- **Integrate Baseline Metric**: Add an explicit BVSE integration or a composition-median baseline to validate learning efficiency.\n"
    
    with open('REPORT.md', 'w') as f:
        f.write(md)
    print("Report generated.")

if __name__ == '__main__':
    phase_8()
