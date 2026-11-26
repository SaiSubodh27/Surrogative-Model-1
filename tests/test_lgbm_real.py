import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, r2_score
import lightgbm as lgb
df = pd.read_csv('datasets/lithium_dataset_full_cleaned.csv')
leakage_cols = ['min_barrier', 'mean_barrier', 'max_barrier', 'num_hops', 'log10_conductivity_300K', 'diffusion_coefficient_300K', 'li_transference_number', 'transference_category']
features = df.select_dtypes(include=[np.number]).drop(columns=leakage_cols, errors='ignore').fillna(0)
target = df['min_barrier'].fillna(0)
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
model = lgb.LGBMRegressor(random_state=42, n_estimators=200)
model.fit(X_train, y_train)
preds = model.predict(X_test)
rmse = root_mean_squared_error(y_test, preds)
print(f'TRUE Ea R2 Score: {r2_score(y_test, preds):.4f}, RMSE: {rmse:.4f}')

target_expo = df['log10_conductivity_300K'].fillna(0)
X_train_e, X_test_e, y_train_e, y_test_e = train_test_split(features, target_expo, test_size=0.2, random_state=42)
model_e = lgb.LGBMRegressor(random_state=42, n_estimators=200)
model_e.fit(X_train_e, y_train_e)
preds_e = model_e.predict(X_test_e)
rmse_e = root_mean_squared_error(y_test_e, preds_e)
print(f'TRUE Expo R2 Score: {r2_score(y_test_e, preds_e):.4f}, RMSE: {rmse_e:.4f}')
