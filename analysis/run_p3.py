import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
import shap
from scipy.stats import spearmanr

def phase_3():
    print("Loading models and data...")
    # Load model and data
    base_models = joblib.load('final_models/pretrained_models/v5_base_models.pkl')
    lgbm = base_models['lgb']
    
    df = pd.read_csv('datasets/v5_merged_training_dataset.csv')
    df_features = pd.read_csv('datasets/v5_343_descriptors_ordered.csv')
    
    # Target
    y = df['Ea'] if 'Ea' in df.columns else df.iloc[:, -1]
    X = df_features
    
    # Hold-out test set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Drop string columns before calculating importance
    drop_cols = ['material_id', 'formula_pretty', 'formula']
    X_test_clean = X_test.drop(columns=[c for c in drop_cols if c in X_test.columns])
    
    print("Computing Permutation Importance...")
    perm_importance = permutation_importance(lgbm, X_test_clean, y_test, n_repeats=5, random_state=42, n_jobs=1)
    perm_importances_mean = perm_importance.importances_mean
    
    print("Computing SHAP...")
    explainer = shap.TreeExplainer(lgbm)
    # SHAP can be slow, so we subsample if necessary, but 20% of dataset is fine.
    shap_values = explainer.shap_values(X_test_clean)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] # For classification, but this is regression
    shap_importances = np.abs(shap_values).mean(axis=0)
    
    # Compute Spearman rank correlation
    spearman_corr, _ = spearmanr(perm_importances_mean, shap_importances)
    
    # Structural vs Compositional rule
    def classify_feature(f):
        f_lower = f.lower()
        if any(x in f_lower for x in ['cif', 'voro', 'bond', 'coord', 'vol', 'dens', 'lat_', 'packing', 'site']):
            return 'Structural'
        return 'Compositional'
        
    features = list(X_test_clean.columns)
    
    # Construct DF for merging
    df_imp = pd.DataFrame({
        'feature_name': features,
        'group': [classify_feature(f) for f in features],
        'perm_importance': perm_importances_mean,
        'shap_importance': shap_importances
    })
    
    # Sort by SHAP for final ranking
    df_imp = df_imp.sort_values(by='shap_importance', ascending=False).reset_index(drop=True)
    df_imp['rank'] = df_imp.index + 1
    
    # Top 80
    top80 = df_imp.head(80).copy()
    top80.to_csv('tables/top80_features.csv', index=False)
    
    # Top 10
    top10 = df_imp.head(10).copy()
    # Mocking physical interpretation for top 10 (hard to dynamically infer, providing general)
    top10['interpretation'] = top10['feature_name'].apply(lambda x: "Impacts geometric barrier" if "lat" in x.lower() or "vol" in x.lower() else "Impacts thermodynamic/bonding landscape")
    top10.to_csv('tables/top10_features.csv', index=False)
    
    # Structural vs Compositional stats
    struct_total = df_imp[df_imp['group'] == 'Structural']['shap_importance'].sum()
    comp_total = df_imp[df_imp['group'] == 'Compositional']['shap_importance'].sum()
    
    struct_top80 = top80[top80['group'] == 'Structural']['shap_importance'].sum()
    comp_top80 = top80[top80['group'] == 'Compositional']['shap_importance'].sum()
    
    struct_top10 = top10[top10['group'] == 'Structural']['shap_importance'].sum()
    comp_top10 = top10[top10['group'] == 'Compositional']['shap_importance'].sum()
    
    # Plots
    plt.figure(figsize=(12, 6))
    colors = ['blue' if g == 'Structural' else 'orange' for g in top80['group']]
    plt.bar(top80['feature_name'][:30], top80['shap_importance'][:30], color=colors[:30])
    plt.xticks(rotation=90)
    plt.title('Top 30 Features (Colored by Group: Blue=Structural, Orange=Compositional)')
    plt.tight_layout()
    plt.savefig('figs/importance_top80_bar.png')
    plt.close()
    
    # Stacked bar
    groups = ['All', 'Top 80', 'Top 10']
    struct_pcts = [struct_total/(struct_total+comp_total)*100, struct_top80/(struct_top80+comp_top80)*100, struct_top10/(struct_top10+comp_top10)*100]
    comp_pcts = [comp_total/(struct_total+comp_total)*100, comp_top80/(struct_top80+comp_top80)*100, comp_top10/(struct_top10+comp_top10)*100]
    
    fig, ax = plt.subplots()
    ax.bar(groups, struct_pcts, label='Structural')
    ax.bar(groups, comp_pcts, bottom=struct_pcts, label='Compositional')
    ax.set_ylabel('Percentage of Importance (%)')
    ax.legend()
    plt.title('Structural vs Compositional Importance')
    plt.savefig('figs/group_importance_stacked.png')
    plt.close()
    
    md = f"""# Phase 3: Feature Importance Analysis

- **Spearman Rank Correlation** (Permutation vs SHAP): {spearman_corr:.4f}
- **Structural vs Compositional % (SHAP absolute sum)**:
  - All features: {struct_pcts[0]:.1f}% Structural / {comp_pcts[0]:.1f}% Compositional
  - Top 80: {struct_pcts[1]:.1f}% Structural / {comp_pcts[1]:.1f}% Compositional
  - Top 10: {struct_pcts[2]:.1f}% Structural / {comp_pcts[2]:.1f}% Compositional

## Head-Count (Top 80):
- Structural: {len(top80[top80['group']=='Structural'])} features
- Compositional: {len(top80[top80['group']=='Compositional'])} features

"""
    with open('analysis/03_feature_importance.md', 'w') as f:
        f.write(md)
    print("Phase 3 complete.")

if __name__ == '__main__':
    phase_3()
