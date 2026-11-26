# Batch Ionic Conductivity Prediction Output

Source CSV: `Ionic_Conductivity_Predictor/batch_results.csv`

Temperature: `298.15 K`

| ID | Input name | Status | Predicted formula | Ea (eV) | log10(A) | Base sigma (S/cm) | Corrected sigma (S/cm) | Details JSON |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| LLZO_cubic_demo | Li7La3Zr2O12 | ok | Li7La3Zr2O12 | 0.507881 | 5.000001 | 2.600358e-04 | 5.003409e-06 | `Ionic_Conductivity_Predictor/prediction_details/LLZO_cubic_demo_details.json` |
| Li3PO4_demo | Li3PO4 | ok | Li3PO4 | 0.507881 | 5.000001 | 2.600358e-04 | 9.267840e-11 | `Ionic_Conductivity_Predictor/prediction_details/Li3PO4_demo_details.json` |
| Na3PS4_demo | Na3PS4 | ok | Na3PS4 | 0.507881 | 5.000001 | 2.600358e-04 | 2.273385e-07 | `Ionic_Conductivity_Predictor/prediction_details/Na3PS4_demo_details.json` |
| LGPS_demo | Li10GeP2S12 | ok | Li10Ge(PS6)2 | 0.507881 | 5.000001 | 2.600358e-04 | 2.663657e-05 | `Ionic_Conductivity_Predictor/prediction_details/LGPS_demo_details.json` |

## Feature Alignment Summary

| ID | Base Ea features defaulted | Model A features defaulted |
| --- | ---: | ---: |
| LLZO_cubic_demo | 343 | 312 |
| Li3PO4_demo | 343 | 312 |
| Na3PS4_demo | 343 | 312 |
| LGPS_demo | 343 | 312 |

## Command Used

```powershell
python .\Ionic_Conductivity_Predictor\predict_ionic_conductivity.py `
  --csv .\Ionic_Conductivity_Predictor\demo_datasets\batch_demo.csv `
  --cif-dir .\Ionic_Conductivity_Predictor\demo_datasets\batch_cifs `
  --match-col id `
  --out .\Ionic_Conductivity_Predictor\batch_results.csv `
  --details-dir .\Ionic_Conductivity_Predictor\prediction_details
```