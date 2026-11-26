import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import lightgbm as lgb

print('Loading dataset...')
df = pd.read_csv('datasets/lithium_dataset_full_cleaned.csv')
print(f'Rows: {len(df)}')

features = df.select_dtypes(include=[np.number]).drop(columns=['min_barrier', 'log10_conductivity_300K', 'diffusion_coefficient_300K']).fillna(0)
target = df['min_barrier'].fillna(0)

X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

print('Training LightGBM...')
model = lgb.LGBMRegressor(random_state=42, n_estimators=200)
model.fit(X_train, y_train)

print('Evaluating...')
preds = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print('--- LightGBM Accuracy (Activation Energy Ea) ---')
print(f'RMSE: {rmse:.4f} eV')
print(f'R2 Score: {r2:.4f}')
