import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_model():
    # Load model and encoders
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
        
    train = pd.read_csv('data/Train.csv')
    print("Target Distribution:")
    print(train['Target'].value_counts(normalize=True))
    
    # Feature importance
    # We need the feature names. They are generated in preprocess.py
    # Let's recreate the column list
    from preprocess import preprocess_data
    df_proc, _, _, _ = preprocess_data(train)
    feature_names = df_proc.columns.tolist()
    
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    
    print("\nTop 15 Feature Importances:")
    print(feat_imp.head(15))
    
    # Check for potential interactions or binning
    # e.g. owner_age vs Target
    
if __name__ == "__main__":
    analyze_model()
