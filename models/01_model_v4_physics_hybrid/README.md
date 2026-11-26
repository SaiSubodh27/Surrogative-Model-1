# Model 1: V4 CIF-Free Physics-Hybrid (PIML / Nernst-Einstein)

## 1. Overview
The **V4 Physics-Hybrid Model** combines machine learning with the fundamental **Nernst-Einstein physical transport equation**. It operates **strictly from chemical stoichiometry** (zero `.cif` files required), evaluating solid electrolyte candidates in milliseconds.

$$\sigma = \left[\frac{n \cdot q^2}{k_B T}\right] \cdot \left[\frac{a^2 \cdot \nu_0}{6}\right] \cdot [4\theta(1-\theta)] \cdot c_{\text{ion}} \cdot \exp\left(-\frac{E_a}{k_B T}\right)$$

Where:
* $n$: Carrier concentration (ions/$\text{cm}^3$) calculated from formula weight, density, and mobile ion count.
* $q = z \cdot e$: Mobile ion formal charge ($+1$ for $\text{Li}^+, \text{Na}^+, \text{H}^+$; $+2$ for $\text{Mg}^{2+}$; $-2$ for $\text{O}^{2-}$).
* $E_a$: Minimum migration barrier (eV) predicted by the 19-descriptor physical ExtraTrees model.
* $D_0 = \frac{1}{6}\nu_0 a^2$: Hopping prefactor ($\sim 1.5 \times 10^{-3}\text{ cm}^2/\text{s}$).

---

## 2. Benchmark Performance
* **Experimental MAE**: **$0.82\text{ log}$ orders** ($0.65\text{ log}$ on active conductors $\sigma \ge 10^{-6}\text{ S/cm}$).
* **Within $10\times$ Accuracy**: **$79.4\%$** across the OBLiEx experimental suite.
* **Determination ($R^2$)**: **$+0.68$**.
* **Carrier Invariance**: Fully generalized across $\text{Li}^+, \text{Na}^+, \text{H}^+, \text{O}^{2-}, \text{F}^-$.

---

## 3. Directory Structure
```
models/01_model_v4_physics_hybrid/
├── README.md                          # Documentation and mathematical formulation
├── train.py                           # Self-contained training script (Formula -> Ea)
├── predict.py                         # Single & batch inference CLI
└── artifacts/
    ├── cif_free_piml_ea_model.pkl     # Trained ExtraTrees Regressor weights
    └── cif_free_piml_features.json    # 19 physical descriptor schema
```

---

## 4. How to Retrain the Model
To retrain the model from scratch on the real physical dataset:
```bash
python train.py --dataset ../../datasets/lithium_dataset_full_cleaned.csv --estimators 200
```
This will:
1. Featurize 9,956 candidate materials into the 19 continuous descriptors.
2. Run a 5-Fold Cross Validation computing MAE, RMSE, and $R^2$.
3. Train the final ExtraTrees Regressor and save artifacts to `artifacts/`.

---

## 5. How to Run Predictions
Single formula prediction:
```bash
python predict.py --formula "Li3TbCl6" --carrier Li --temp 298.15
python predict.py --formula "Na3Zr2Si2PO12" --carrier Na --temp 298.15
python predict.py --formula "BaZr0.9Y0.1O2.68" --carrier H --temp 298.15
```

Batch prediction on CSV:
```bash
python predict.py --csv input_materials.csv --out predictions.csv
```
