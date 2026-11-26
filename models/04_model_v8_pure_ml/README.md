# Model 4: V8 Pure ML Geometric Pipeline (300+ Features)

## 1. Overview
The **V8 Pure ML Model** is a 3D crystallographic structure regressor that bypasses prefactor assumptions by directly mapping crystal coordinates to the **DFT minimum migration barrier ($E_a$ in eV)**:

* **Descriptors (300+)**:
  * Nearest-neighbor coordination and bond distances (CrystalNN).
  * Wyckoff site distributions and symmetry operations.
  * Lithium sublattice dimensionality (1D vs 2D vs 3D percolation pathways).
* **Regressor**: ExtraTrees Regressor pipeline with median imputation and feature normalization.

---

## 2. Directory Structure
```
models/04_model_v8_pure_ml/
├── README.md                          # Technical overview and limitations
├── train.py                           # Full pipeline retraining script
├── predict.py                         # 3D CIF feature extraction & prediction CLI
└── artifacts/
    ├── v8_ea_model.pkl                # Trained ExtraTrees pipeline weights
    └── v8_features.json               # 300+ feature name schema
```

---

## 3. How to Retrain the Model
To retrain V8 on the 9,956 DFT simulation dataset:
```bash
python train.py --dataset ../../datasets/v8_training_dataset.csv --estimators 300
```
This will:
1. Load all 9,956 DFT materials.
2. Filter out target leakage columns (`log10_conductivity_300K`, `li_transference_number`, etc.).
3. Execute 5-fold cross validation.
4. Train the final ExtraTrees pipeline and serialize weights to `artifacts/`.

---

## 4. How to Run Predictions
Single CIF file:
```bash
python predict.py --cif ../../1541472.cif --temp 298.15
```

Batch folder of CIF files:
```bash
python predict.py --cif-dir ../../cif_files/ --out v8_predictions.csv
```
