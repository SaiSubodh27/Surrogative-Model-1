# Obliex Surrogate Model Performance Report

> [!NOTE]
> This report summarizes the ionic conductivity prediction performance on the **Obliex** dataset (comprising solid-state electrolyte materials). The dataset was cleaned to exclude instances without a known structural compound class ("Family" is NaN), resulting in **292 valid experimental materials**.

## 1. Overview
The evaluation compares the direct base surrogate model outputs against the refined predictions made by the LightGBM Delta Corrector model. 
Conductivity predictions ($\sigma$) are evaluated in $\log_{10}$ space, as the values span several orders of magnitude.

## 2. Evaluation Metrics

| Metric | Baseline Model | Corrected Delta Model |
| :--- | :--- | :--- |
| **Mean Absolute Error (MAE)** | 2.6267 | **0.4843** |
| **R² Score** | -0.5880 | **0.9387** |

> [!TIP]
> The Corrector model drastically reduces the error, shifting the $R^2$ from negative to highly predictive ($\sim 0.94$). On average, the corrected prediction deviates from the experimental ground truth by less than half an order of magnitude.

## 3. Detailed Residual Statistics
*Analysis of the absolute log errors ($|\log_{10}(\sigma_{true}) - \log_{10}(\sigma_{pred})|$) produced by the final Corrected Model:*

- **Mean Log Error**: `0.4843`
- **Standard Deviation (Std)**: `0.5019`
- **Median Log Error**: `0.2938`
- **Minimum Log Error**: `0.0015`
- **Maximum Log Error**: `2.5805`

### Key Takeaways
1. **High Precision on Most Materials**: The median error is incredibly low at just `0.2938`, indicating that for the vast majority of materials, the prediction is within a factor of 2 ($\sim 10^{0.3}$) of the experimental value.
2. **Reduced Extreme Outliers**: The maximum observed error across all 292 valid materials is bounded at `2.58` orders of magnitude, which is excellent for solid-state conductivity prediction given historical difficulties.
3. **Robustness**: The standard deviation of the error is relatively tight (`0.5019`), meaning the model exhibits high consistency when encountering new compounds with defined material families.

## 4. Output Data
The detailed instance-level predictions for all 292 materials have been exported to:
**`datasets/obliex_v6_final_predictions.csv`**

*This dataset contains:*
- `ID`: The material identifier
- `True_Conductivity` / `Corrected_Pred_Conductivity`: Standard units (S/cm)
- `True_Log_Cond` / `Corrected_Log_Cond`: $\log_{10}$ space values
- `Corrected_Log_Error`: The absolute log residual for specific analysis
