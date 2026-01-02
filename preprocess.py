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
    numerical_cols = list(df_proc.select_dtypes(include=['float64', 'int64']).columns)
    categorical_cols = list(df_proc.select_dtypes(include=['object']).columns)
    
    # Handle numerical missing values (median)
    for col in numerical_cols:
        df_proc[col] = df_proc[col].fillna(df_proc[col].median())
        
    # Feature Engineering: Financial Ratios
    df_proc['expense_ratio'] = df_proc['business_expenses'] / (df_proc['business_turnover'] + 1e-6)
    df_proc['income_to_expense'] = df_proc['personal_income'] / (df_proc['business_expenses'] + 1e-6)
    
    # Feature Engineering: Country-based Aggregations
    for col in ['personal_income', 'business_turnover', 'business_expenses']:
        country_avg = df_proc.groupby('country')[col].transform('mean')
        df_proc[f'{col}_vs_country_avg'] = df_proc[col] / (country_avg + 1e-6)
        
    # Feature Engineering: Age Binning
    df_proc['owner_age_bin'] = pd.cut(df_proc['owner_age'], bins=[0, 25, 40, 60, 120], labels=['Young', 'Middle', 'Senior', 'Veteran'])
    df_proc['owner_age_bin'] = df_proc['owner_age_bin'].astype(str) # Convert to string to avoid categorical issues
    if 'owner_age_bin' not in categorical_cols:
        categorical_cols.append('owner_age_bin')
    
    # Update numerical_cols list after adding ratios
    new_num_cols = ['expense_ratio', 'income_to_expense', 'personal_income_vs_country_avg', 
                    'business_turnover_vs_country_avg', 'business_expenses_vs_country_avg']
    for c in new_num_cols:
        if c not in numerical_cols:
            numerical_cols.append(c)

    # Apply log transform to skewed variables
    for col in ['personal_income', 'business_expenses', 'business_turnover']:
        df_proc[col] = np.log1p(df_proc[col])
            
    # Handle categorical missing values ("Missing")
    for col in categorical_cols:
        df_proc[col] = df_proc[col].fillna('Missing')
        df_proc[col] = df_proc[col].astype(str).replace('nan', 'Missing')
        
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
            # Fit on the current column (train)
            df_proc[col] = encoders[col].fit_transform(df_proc[col])
        else:
            # Handle unseen labels in test set
            classes = list(encoders[col].classes_)
            # If 'Missing' isn't in classes, add it (though it should be)
            if 'Missing' not in classes:
                df_proc[col] = df_proc[col].apply(lambda x: x if x in classes else classes[0])
            else:
                df_proc[col] = df_proc[col].apply(lambda x: x if x in classes else 'Missing')
            df_proc[col] = encoders[col].transform(df_proc[col])
            
    return df_proc, target, ids, encoders

if __name__ == "__main__":
    train = pd.read_csv('data/Train.csv')
    df_proc, target, ids, encoders = preprocess_data(train)
    print("Preprocessed shape:", df_proc.shape)
    print("Columns:", df_proc.columns.tolist())
    print("Target unique values:", np.unique(target))
