import pandas as pd
import numpy as np

train = pd.read_csv('data/Train.csv')
test = pd.read_csv('data/Test.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)

print("\nTarget distribution:")
print(train['Target'].value_counts(normalize=True))

print("\nMissing values (Train):")
missing = train.isnull().sum()
print(missing[missing > 0])

print("\nMissing values (Test):")
missing_test = test.isnull().sum()
print(missing_test[missing_test > 0])

print("\nCategorical features unique values:")
for col in train.select_dtypes(include=['object']).columns:
    if col not in ['ID', 'Target']:
        print(f"{col}: {train[col].nunique()} unique values")

print("\nNumerical features description:")
print(train.describe())
