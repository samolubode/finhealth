import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def preprocess_data(df, encoders=None, is_train=True):
    df_proc = df.copy()
    
    # ID is not a feature
    ids = df_proc['ID']
    df_proc = df_proc.drop(columns=['ID'])
    
    # Target variable handling
    target = None
    if 'Target' in df_proc.columns:
        target = df_proc['Target']
        df_proc = df_proc.drop(columns=['Target'])
    
    # Feature Engineering: Combine business years and months
    df_proc['business_age_months'] = df_proc['business_age_months'].fillna(0)
    df_proc['total_business_age'] = df_proc['business_age_years'] * 12 + df_proc['business_age_months']
    df_proc = df_proc.drop(columns=['business_age_years', 'business_age_months'])
    
    # Numerical and Categorical columns
    numerical_cols = df_proc.select_dtypes(include=['float64', 'int64']).columns
    categorical_cols = df_proc.select_dtypes(include=['object']).columns
    
    # Handle numerical missing values (median)
    for col in numerical_cols:
        df_proc[col] = df_proc[col].fillna(df_proc[col].median())
        
        # Apply log transform to skewed variables
        if col in ['personal_income', 'business_expenses', 'business_turnover']:
            df_proc[col] = np.log1p(df_proc[col])
            
    # Handle categorical missing values ("Missing")
    for col in categorical_cols:
        df_proc[col] = df_proc[col].fillna('Missing')
        
    # Categorical Encoding
    if encoders is None:
        encoders = {}
        target_encoder = LabelEncoder()
        if target is not None:
            target = target_encoder.fit_transform(target)
            encoders['Target'] = target_encoder
            
    for col in categorical_cols:
        if col not in encoders:
            encoders[col] = LabelEncoder()
            # Fit on both train/test if possible? No, follow standard practice.
            # Convert to string to avoid type issues with 'Missing'
            df_proc[col] = df_proc[col].astype(str)
            df_proc[col] = encoders[col].fit_transform(df_proc[col])
        else:
            # Handle unseen labels in test set
            df_proc[col] = df_proc[col].astype(str)
            # Map unknown labels to a new category or use the most frequent?
            # LabelEncoder isn't great for unseen. Let's map unknown to a placeholder.
            classes = encoders[col].classes_
            df_proc[col] = df_proc[col].map(lambda x: x if x in classes else 'Missing')
            df_proc[col] = encoders[col].transform(df_proc[col])
            
    return df_proc, target, ids, encoders

if __name__ == "__main__":
    train = pd.read_csv('data/Train.csv')
    df_proc, target, ids, encoders = preprocess_data(train)
    print("Preprocessed shape:", df_proc.shape)
    print("Columns:", df_proc.columns.tolist())
    print("Target unique values:", np.unique(target))
