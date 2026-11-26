import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from tabpfn import TabPFNRegressor

print('Loading dataset...')
df = pd.read_csv('datasets/lithium_dataset_full_cleaned.csv')
print(f'Rows: {len(df)}')

# Select numeric features
features = df.select_dtypes(include=[np.number]).drop(columns=['min_barrier', 'log10_conductivity_300K', 'diffusion_coefficient_300K']).fillna(0)
target = df['min_barrier'].fillna(0) # Activation Energy Ea

# TabPFN is optimized for up to 1000-10000 samples and 100 features
# Subsample for speed if necessary
if len(df) > 2000:
    features = features.sample(2000, random_state=42)
    target = target.loc[features.index]

X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

print('Training TabPFNRegressor...')
model = TabPFNRegressor(device='cpu')
model.fit(X_train, y_train)

print('Evaluating...')
preds = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print('--- TabPFN Accuracy (Activation Energy Ea) ---')
print(f'RMSE: {rmse:.4f} eV')
print(f'R2 Score: {r2:.4f}')
