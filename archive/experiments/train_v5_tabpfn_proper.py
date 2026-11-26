import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from tabpfn import TabPFNRegressor
import os

def train_complete_tabpfn():
    dataset_path = 'datasets/v5_merged_training_dataset.csv'
    print(f"Loading fully merged structural dataset from: {dataset_path}...")
    
    if not os.path.exists(dataset_path):
        print(f"File {dataset_path} not found! Did the extraction finish?")
        return
        
    df = pd.read_csv(dataset_path)
    print(f"\nLoaded {df.shape[0]} rows with {df.shape[1]} columns!")
    
    # Exclude leaky tracking proxy columns & strings
    leakage_cols = [
        'min_barrier', 'mean_barrier', 'max_barrier', 'num_hops', 
        'log10_conductivity_300K', 'diffusion_coefficient_300K', 
        'li_transference_number', 'transference_category',
        'composition', 'formula', 'material_id', 'space_group'
    ]
    
    features = df.select_dtypes(include=[np.number]).drop(columns=leakage_cols, errors='ignore').fillna(0)
    target = df['min_barrier'].fillna(0)
    
    print(f"\nFinal Features shape for TabPFN: {features.shape}")
    
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

    print('\nTraining Deep TabPFNRegressor on full 300+ feature set...')
    try:
        model = TabPFNRegressor()
        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        
        print(f'\n======================================================')
        print(f'--- TabPFN Final Results (Activation Energy Ea) ---')
        print(f'RMSE: {rmse:.4f} eV')
        print(f'Final TabPFN R2 Score: {r2:.4f}')
        print(f'======================================================')
    except Exception as e:
        print(f"\nError occurred during TabPFN training: {str(e)}")

if __name__ == '__main__':
    train_complete_tabpfn()