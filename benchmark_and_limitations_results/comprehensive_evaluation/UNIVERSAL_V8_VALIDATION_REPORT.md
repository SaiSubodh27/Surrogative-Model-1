# Universal V8 Upgrade: 32-Material Validation Report

## 1. Overall Performance Comparison

| Model | Count | MAE (log units) | RMSE (log units) | $R^2$ Score | % within 0.5 log units | % within 1.0 log units |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Model 1: Base Surrogate | 29 | 4.239 | 4.977 | -0.719 | 10.3% | 13.8% |
| Model 2: V6 Corrector | 29 | 3.279 | 3.800 | -0.002 | 0.0% | 3.4% |
| Model 3: Legacy V8 (Li-Only) | 32 | 3.427 | 4.443 | -0.403 | 9.4% | 15.6% |
| **Model 4: Universal V8 (Upgraded)** | 32 | **3.920** | 4.735 | -0.593 | 6.2% | 12.5% |

## 2. MAE by Mobile Ion Type (Lower is Better)

| Mobile Ion | Count | Model 1 (Base) | Model 2 (V6) | Model 3 (Legacy V8) | **Model 4 (Universal V8)** | Winner |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ag+** | 3 | 1.814 | 3.193 | 3.149 | **5.202** | **Base** |
| **F-** | 0 | nan | nan | 1.463 | **6.952** | **Leg.V8** |
| **H+** | 4 | 6.168 | 3.234 | 5.558 | **7.226** | **V6** |
| **Li+** | 12 | 4.750 | 2.500 | 2.099 | **2.413** | **Leg.V8** |
| **Na+** | 5 | 4.123 | 2.502 | 1.313 | **6.032** | **Leg.V8** |
| **O2-** | 5 | 3.042 | 6.013 | 8.117 | **2.006** | **Univ.V8** |
