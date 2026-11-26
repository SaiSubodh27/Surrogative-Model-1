# Ionic Conductivity Predictor

This folder is the clean demo version of the IonCast ionic-conductivity workflow.
It does not use Flask or web endpoints. Run the command-line predictor directly
on one CIF file or on a CSV plus a folder of CIFs.

## What This Runs

The script follows the OBLiEx-style workflow:

1. Read a `.cif` crystal structure with `pymatgen`.
2. Extract OBLiEx/Matterverse-style descriptors:
   - stoichiometry features
   - Magpie mean/range/std elemental descriptors
   - valence-orbital features
   - ion-property features
   - density and symmetry features
   - lattice features
   - Li-site descriptors
3. Align extracted features to the deployed v5 models.
4. Predict:
   - activation energy `Ea`
   - pre-exponential factor `A`
   - base ionic conductivity
5. Optionally apply the saved v6 OBLiEx residual corrector.
6. Save a detailed JSON report showing:
   - every extracted numeric feature and value
   - how many model features matched
   - which model features were defaulted to `0.0`
   - individual base/MLP model outputs
   - final base and corrected conductivity

## Folder Contents

```text
Ionic_Conductivity_Predictor/
  predict_ionic_conductivity.py     Main predictor
  README.md                         This guide
  requirements.txt                  Python dependencies
  demo_datasets/
    cifs/                           Single-CIF demo file
    batch_cifs/                     Batch demo CIF files
    demo.csv                        Single demo metadata
    batch_demo.csv                  Batch demo metadata
```

The trained model files are loaded from:

```text
../final_models/pretrained_models/
```

Required model files:

```text
v5_base_models.pkl
v5_mlp_models.pkl
v5_meta_model.pkl
v5_quantile_transformer.pkl
v5_model2_A.pkl
v6_corrector_model.pkl      optional but recommended for OBLiEx-style correction
```

## Setup

From the workspace root:

```powershell
cd "C:\Users\saisu\OneDrive\Desktop\Surroggative modesl"
python -m venv .venv_predictor
.\.venv_predictor\Scripts\Activate.ps1
pip install -r .\Ionic_Conductivity_Predictor\requirements.txt
```

If your existing environment already has `pymatgen`, `matminer`, `lightgbm`,
`xgboost`, `catboost`, `scikit-learn`, `pandas`, and `numpy`, you can use that
environment instead.

## Run One CIF

```powershell
python .\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py `
  --cif .\Ionic_Conductivity_Predictor\demo_datasets\cifs\LLZO_cubic_demo.cif `
  --details-json .\Ionic_Conductivity_Predictor\LLZO_details.json
```

The terminal prints a summary. The JSON file contains the full feature and model
audit.

## Run The Batch Demo

```powershell
python .\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py `
  --csv .\Ionic_Conductivity_Predictor\demo_datasets\batch_demo.csv `
  --cif-dir .\Ionic_Conductivity_Predictor\demo_datasets\batch_cifs `
  --match-col id `
  --out .\Ionic_Conductivity_Predictor\batch_results.csv `
  --details-dir .\Ionic_Conductivity_Predictor\prediction_details
```

Outputs:

```text
batch_results.csv                  Summary table
prediction_details/*_details.json  Full per-material audit
```

## Run Your Own Dataset

Prepare:

1. A CSV with an ID column, for example:

```csv
id,name
sample_001,My material
sample_002,Another material
```

2. A CIF folder with matching file names:

```text
sample_001.cif
sample_002.cif
```

Run:

```powershell
python .\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py `
  --csv path\to\your_dataset.csv `
  --cif-dir path\to\your_cifs `
  --match-col id `
  --out path\to\results.csv `
  --details-dir path\to\details
```

## Important Notes

- The v5 models expect many features that cannot be extracted from a CIF alone,
  such as DFT/database features and diffusion/barrier simulation outputs.
- Missing expected model columns are explicitly filled with `0.0`, and the JSON
  report lists them.
- The v6 corrector was trained on OBLiEx experimental residuals. It is useful
  for demonstrating the OBLiEx-style correction, but for a truly new domain it
  should be validated against known conductivity values.
- Use `--no-corrector` if you only want the raw v5 model prediction:

```powershell
python .\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py --cif path\to\file.cif --no-corrector
```
