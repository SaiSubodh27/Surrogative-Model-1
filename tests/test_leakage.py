import pandas as pd
import numpy as np

df = pd.read_csv('datasets/lithium_dataset_full_cleaned.csv')
corr = df.select_dtypes(include=[np.number]).corr()['min_barrier'].abs().sort_values(ascending=False)
print("Top correlations with min_barrier:")
print(corr.head(15))
