import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, f1_score
import pickle
from preprocess import preprocess_data

def train_model():
    # Load data
    train = pd.read_csv('data/Train.csv')
    
    # Preprocess
    X, y, ids, encoders = preprocess_data(train)
    
    # Hyperparameter Search Space
    param_dist = {
        'n_estimators': [1000, 2000],
        'learning_rate': [0.01, 0.03, 0.05],
        'max_depth': [4, 6, 8],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'gamma': [0, 0.1, 0.5],
        'min_child_weight': [1, 3, 5]
    }
    
    # Stratified CV for the search
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    base_model_no_es = xgb.XGBClassifier(
        random_state=42,
        eval_metric='mlogloss'
    )
    
    print("Starting Hyperparameter Tuning (Randomized Search)...")
    search = RandomizedSearchCV(
        base_model_no_es, 
        param_distributions=param_dist, 
        n_iter=30, 
        scoring='f1_weighted', 
        cv=skf, 
        verbose=1, 
        random_state=42,
        n_jobs=-1
    )
    
    search.fit(X, y)
    
    print("Best Parameters:", search.best_params_)
    print("Best CV F1-Score:", search.best_score_)
    
    best_model = search.best_estimator_
    
    # Final Cross-validation with best model to see improved scores
    print("\nRunning Cross-Validation with Best Model...")
    final_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores_acc = []
    scores_f1 = []
    
    for fold, (train_idx, val_idx) in enumerate(final_skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Re-enable early stopping for the final evaluation folds
        fold_model = xgb.XGBClassifier(**search.best_params_, random_state=42, eval_metric='mlogloss', early_stopping_rounds=50)
        fold_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        preds = fold_model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average='weighted')
        
        scores_acc.append(acc)
        scores_f1.append(f1)
        print(f"Fold {fold+1}: Accuracy = {acc:.4f}, F1-Score = {f1:.4f}")
        
    print(f"\nMean Accuracy: {np.mean(scores_acc):.4f}")
    print(f"Mean F1-Score: {np.mean(scores_f1):.4f}")
    
    # Final train on all data
    print("\nTraining on full dataset...")
    best_model.fit(X, y)
    
    # Save model and encoders
    with open('model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open('encoders.pkl', 'wb') as f:
        pickle.dump(encoders, f)
    
    print("Improved model and encoders saved.")

if __name__ == "__main__":
    train_model()
