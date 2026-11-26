import pandas as pd, numpy as np
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv('benchmark_and_limitations_results/zip_eval/zip_benchmark_results.csv')

def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    r2 = r2_score(y_true, y_pred)
    within_05 = np.mean(np.abs(y_true - y_pred) <= 0.5) * 100
    within_10 = np.mean(np.abs(y_true - y_pred) <= 1.0) * 100
    return {
        'MAE': round(mae, 3),
        'RMSE': round(rmse, 3),
        'R2': round(r2, 3),
        'p05': round(within_05, 1),
        'p10': round(within_10, 1)
    }

models = [
    ('Physics Nernst-Einstein (No CIF)', 'NE_Log_Sigma'),
    ('V8 + Nernst-Einstein Hybrid', 'V8_Hybrid_Log_Sigma'),
    ('Model 2 (V6 Corrector)', 'V6_Log_Sigma')
]

print("=== ALL 971 MATERIALS ===")
for name, col in models:
    res = compute_metrics(df['True_Log_Sigma'], df[col])
    print(f"{name:35s}: MAE = {res['MAE']} | RMSE = {res['RMSE']} | R2 = {res['R2']} | within 1 log: {res['p10']}%")

print("\n=== LITHIUM CONDUCTORS (712 MATERIALS) ===")
df_li = df[df['Mobile_Ion'] == 'Li']
for name, col in models:
    res = compute_metrics(df_li['True_Log_Sigma'], df_li[col])
    print(f"{name:35s}: MAE = {res['MAE']} | RMSE = {res['RMSE']} | R2 = {res['R2']} | within 1 log: {res['p10']}%")

print("\n=== SODIUM CONDUCTORS (259 MATERIALS) ===")
df_na = df[df['Mobile_Ion'] == 'Na']
for name, col in models:
    res = compute_metrics(df_na['True_Log_Sigma'], df_na[col])
    print(f"{name:35s}: MAE = {res['MAE']} | RMSE = {res['RMSE']} | R2 = {res['R2']} | within 1 log: {res['p10']}%")
