# IonCast Master Architecture: The 4 Models Framework

This directory organizes the **4 core model generations** developed in the IonCast solid-state electrolyte discovery project into self-contained, reproducible packages.

Each folder contains:
1. `README.md` with complete physical equations, benchmark metrics, and usage instructions.
2. `train.py` for retraining the model from scratch on the real physical/experimental datasets.
3. `predict.py` for running single and batch predictions.
4. `artifacts/` containing the serialized model weights, feature schema, and transformers.

---

## The 4 Model Generations at a Glance

| Folder | Model | Input Type | Physical Engine | Target Output | Key Benefit / Limitation |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`01_model_v4_physics_hybrid/`** | **V4 Physics-Hybrid** | **Chemical Formula** | Nernst-Einstein Bounded Diffusion | $\sigma_{\text{RT}}\text{ (S/cm)}$ & $E_a\text{ (eV)}$ | **Best experimental accuracy ($0.65-0.82\text{ log}$ MAE).** CIF-free, multi-ion ($\text{Li}^+, \text{Na}^+, \text{H}^+, \text{O}^{2-}$), strictly bounded. |
| **`02_model_v5_base_surrogate/`** | **V5 Base Surrogate** | **3D CIF file** | Arrhenius Stacking Ensemble | $E_a\text{ (eV)}$ & $\log_{10} A$ | General physical baseline across 12 orders of magnitude ($10^{-14}$ to $10^{-2}$). Unbounded on argyrodites. |
| **`03_model_v6_obliex_corrector/`** | **V6 OBLiEx Corrector** | **3D CIF / Features** | Empirical Delta-Learning | $\Delta\log_{10}\sigma$ residual | **Retrained with REAL features** from `obliex_with_features.csv` to eliminate the constant flatline bug. |
| **`04_model_v8_pure_ml/`** | **V8 Pure ML Pipeline** | **3D CIF file** | ExtraTrees on 300+ Geometric Descriptors | Minimum migration barrier $E_a\text{ (eV)}$ | Detailed 3D Wyckoff & bond geometry analysis for Lithium crystals. Hardcoded to $\text{Li}^+$. |

---

## Directory Layout

```
models/
├── README.md                              # This Master Guide
├── 01_model_v4_physics_hybrid/            # V4 PIML Nernst-Einstein Model (CIF-free, Multi-ion)
│   ├── README.md
│   ├── train.py
│   ├── predict.py
│   └── artifacts/
│       ├── cif_free_piml_ea_model.pkl
│       └── cif_free_piml_features.json
├── 02_model_v5_base_surrogate/            # V5 343-Descriptor Arrhenius Ensemble (CIF-based)
│   ├── README.md
│   ├── train.py
│   ├── predict.py
│   └── artifacts/
│       ├── v5_base_models.pkl
│       ├── v5_meta_model.pkl
│       ├── v5_model2_A.pkl
│       └── v5_quantile_transformer.pkl
├── 03_model_v6_obliex_corrector/          # V6 OBLiEx Domain Adaptation Corrector (Delta-learner)
│   ├── README.md
│   ├── train.py
│   ├── predict.py
│   └── artifacts/
│       ├── v6_corrector_model.pkl
│       └── v6_features.json
└── 04_model_v8_pure_ml/                   # V8 Pure ML Geometric Regressor (300+ features)
    ├── README.md
    ├── train.py
    ├── predict.py
    └── artifacts/
        ├── v8_ea_model.pkl
        └── v8_features.json
```

---

## How to Retrain Any of the 4 Models

Each model can be retrained independently with its self-contained script using real outputs and real datasets:

```bash
# 1. Retrain V4 Physics-Hybrid Model (CIF-free)
cd models/01_model_v4_physics_hybrid
python train.py --dataset ../../datasets/lithium_dataset_full_cleaned.csv

# 2. Retrain V5 Base Surrogate Arrhenius Model (343 features)
cd ../02_model_v5_base_surrogate
python train.py --dataset ../../datasets/v5_merged_training_dataset.csv

# 3. Retrain V6 OBLiEx Corrector Model (REAL 145 features, no noise!)
cd ../03_model_v6_obliex_corrector
python train.py --dataset ../../datasets/obliex_with_features.csv

# 4. Retrain V8 Pure ML Model (300+ descriptors)
cd ../04_model_v8_pure_ml
python train.py --dataset ../../datasets/v8_training_dataset.csv
```

---

## Recommended Screening Protocol
1. **Tier 1 (Fast Screening)**: Run **V4** on candidate formulas. It filters out ~93% of non-viable materials in milliseconds across any mobile carrier.
2. **Tier 2 (Structural Validation)**: For top candidates with crystallographic data, run **V5** and **V8** on the `.cif` to analyze lattice channel bottlenecks and Wyckoff site occupancies.
3. **Tier 3 (Experimental Adjustment)**: Apply **V6** for fine-tuning lithium solid electrolytes within the experimental OBLiEx domain.
