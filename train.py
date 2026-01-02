import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
import pickle
from preprocess import preprocess_data

def train_model():
    # Load data
    train = pd.read_csv('data/Train.csv')
    
    # Preprocess
    X, y, ids, encoders = preprocess_data(train)
    
    # Initialize model
    model = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric='mlogloss',
        early_stopping_rounds=50
    )
    
    # Cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores_acc = []
    scores_f1 = []
    
    print("Starting Cross-Validation...")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average='weighted')
        
        scores_acc.append(acc)
        scores_f1.append(f1)
        
        print(f"Fold {fold+1}: Accuracy = {acc:.4f}, F1-Score = {f1:.4f}")
        
    print(f"\nMean Accuracy: {np.mean(scores_acc):.4f}")
    print(f"Mean F1-Score: {np.mean(scores_f1):.4f}")
    
    # Final train on all data
    print("\nTraining on full dataset...")
    model.set_params(early_stopping_rounds=None, use_label_encoder=None)
    model.fit(X, y)
    
    # Save model and encoders
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('encoders.pkl', 'wb') as f:
        pickle.dump(encoders, f)
    
    print("Model and encoders saved to model.pkl and encoders.pkl")

if __name__ == "__main__":
    train_model()
