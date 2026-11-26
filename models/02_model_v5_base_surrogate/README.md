# Model 2: V5 Base Surrogate Arrhenius Model (343 Features)

## 1. Overview
The **V5 Base Surrogate Model** is an Arrhenius-grounded crystallographic regressor. It ingests 3D CIF files, extracts 343 Voronoi polyhedra, bonding geometry, and Magpie physical descriptors, and decomposes conductivity into:

$$\sigma(T) = A \cdot \exp\left(-\frac{E_a}{k_B T}\right)$$

* **$E_a$ Ensemble**: Stacked GBDT (LightGBM, ExtraTrees, GradientBoosting) + Multi-Layer Perceptrons through a QuantileTransformer, combined via RidgeCV Meta-Learner.
* **Prefactor Model A**: Predicts $\log_{10} A$ from crystallographic site openness and elemental polarizabilities.

---

## 2. Directory Structure
```
models/02_model_v5_base_surrogate/
├── README.md                          # Technical overview and usage
├── train.py                           # Full pipeline retraining script
├── predict.py                         # CIF inference CLI
└── artifacts/
    ├── v5_base_models.pkl             # GBDT ensemble weights for Ea
    ├── v5_meta_model.pkl              # RidgeCV stacking meta-learner
    ├── v5_model2_A.pkl                # Prefactor log10(A) model
    ├── v5_mlp_models.pkl              # PyTorch / MLP models
    └── v5_quantile_transformer.pkl    # 343-feature distribution transformer
```

---

## 3. How to Retrain the Model
To retrain the V5 pipeline on the merged 343-descriptor dataset:
```bash
python train.py --dataset ../../datasets/v5_merged_training_dataset.csv
```
This fits the QuantileTransformer, trains the GBDT ensemble, fits the Meta-Learner, trains the prefactor model, and serializes the new weights directly to `artifacts/`.

---

## 4. How to Run Predictions
Single CIF file:
```bash
python predict.py --cif ../../1541472.cif --temp 298.15
```

Batch folder of CIF files:
```bash
python predict.py --cif-dir ../../cif_files/ --out v5_predictions.csv
```
