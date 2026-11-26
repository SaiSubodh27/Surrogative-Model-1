import matplotlib.pyplot as plt
import os

def phase_2():
    md = """# Phase 2: End-to-End Workflow Documentation

This section provides a rigorous, master's-level walkthrough of the **IonCast** prediction pipeline.

## 1. Data Ingestion & Sanitization
The pipeline begins by ingesting structural information, primarily from CIF (Crystallographic Information File) formats. 
- **Parsing**: `pymatgen` is used to load and sanitize the crystal structures.
- **Sanitization**: Structures are standardized (e.g. primitive cell reduction, oxidation state decoration if required). 

## 2. Featurization (The 343-Dimensional Manifold)
The core of the representation relies on generating physically invariant descriptors.
- **Compositional Descriptors**: Utilizing elemental statistics (Magpie) for means, variances, max, and min of elemental properties.
- **Structural Descriptors**: Using geometric and topological metrics (Voronoi polyhedra, packing fractions, bond lengths, unit cell parameters).
- **Output**: A 343-dimensional vector for each material.

## 3. Imputation and Scaling
- **Imputation**: Missing values are imputed using the **median** of the training distribution. Features with excessive missingness (>20%) flag the material as `PROVISIONAL`.
- **Scaling**: A custom `QuantileTransformer` maps the heavily skewed physical features (like volume or density) into a stable Gaussian $\mathcal{N}(0, 1)$ distribution. This is critical for stabilizing the Neural Network base learners.

## 4. Level-0 Base Learners (Heterogeneous Ensemble)
The transformed data is fed into an ensemble of diverse base learners:
- **Tree-based Models**: LightGBM, XGBoost, CatBoost, HistGradientBoosting, ExtraTrees.
- **Neural Networks**: MLP-1 (512-256-128-64 ReLU) and MLP-2 (256-256-256 Tanh).

## 5. Level-1 Meta-Model (Stacking)
- **Aggregation**: A `RidgeCV` meta-model combines the predictions from the 7 base learners.
- **Output**: The intrinsic **Activation Energy ($E_a$)** in eV.

## 6. Prefactor Model (A)
- A separate LightGBM model estimates the vibrational prefactor $\log_{10}(A)$.
- *Note on limitation*: Many simulation-output columns required for highly accurate prefactor estimates are unavailable directly from CIFs.

## 7. Experimental Domain Adaptation ($v6$ Corrector)
- **The Gap**: Ideal DFT structures vs. sintered ceramic pellets (grain boundaries, tortuosity).
- **Delta-Learning**: The $v6$ LightGBM corrector takes the structural/compositional features and the base model's predictions to predict the **experimental baseline conductivity** across 321 OBLiEx real solid-state electrolytes.

## 8. Final Arrhenius Prediction
The fully calibrated predictions for $E_a$ and $\log_{10}(A)$ are swept across temperature ($T$) using the Arrhenius relation to output $\sigma(T)$.
"""
    with open('analysis/02_workflow.md', 'w') as f:
        f.write(md)

    # Generate workflow diagram
    plt.figure(figsize=(10, 8))
    plt.axis('off')
    
    # Create simple text boxes for the flowchart
    boxes = [
        ("Input CIF/CSV", 0.5, 0.95),
        ("Featurization (343 features)", 0.5, 0.85),
        ("Imputation & Quantile Scaling", 0.5, 0.75),
        ("Level-0 Ensemble\n(5 Trees + 2 MLPs)", 0.5, 0.60),
        ("RidgeCV Meta-Model (E_a)", 0.3, 0.45),
        ("Prefactor Model (log A)", 0.7, 0.45),
        ("v6 OBLiEx Corrector", 0.5, 0.30),
        ("Arrhenius Sweep σ(T)", 0.5, 0.15)
    ]
    
    for text, x, y in boxes:
        plt.text(x, y, text, ha='center', va='center', size=12,
                 bbox=dict(boxstyle="round,pad=0.5", fc="lightblue", ec="black", lw=2))
                 
    # Draw arrows
    arrows = [
        (0.5, 0.91, 0.5, 0.88),
        (0.5, 0.81, 0.5, 0.78),
        (0.5, 0.71, 0.5, 0.65),
        (0.5, 0.55, 0.3, 0.49),
        (0.5, 0.55, 0.7, 0.49),
        (0.3, 0.41, 0.5, 0.34),
        (0.7, 0.41, 0.5, 0.34),
        (0.5, 0.26, 0.5, 0.19)
    ]
    
    for x1, y1, x2, y2 in arrows:
        plt.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=2))
        
    plt.title("IonCast Workflow Architecture", fontsize=16)
    plt.savefig('figs/workflow.png', bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    phase_2()
