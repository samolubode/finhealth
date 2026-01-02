import pandas as pd
import numpy as np
import pickle
from preprocess import preprocess_data

def generate_predictions():
    # Load model and encoders
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
        
    # Load test data
    test = pd.read_csv('data/Test.csv')
    
    # Preprocess test data
    # Note: we pass the encoders from training
    X_test, _, ids, _ = preprocess_data(test, encoders=encoders, is_train=False)
    
    # Predict
    preds = model.predict(X_test)
    
    # Decode target labels
    target_encoder = encoders['Target']
    preds_labels = target_encoder.inverse_transform(preds)
    
    # Create submission
    submission = pd.DataFrame({
        'ID': ids,
        'Target': preds_labels
    })
    
    submission.to_csv('submission.csv', index=False)
    print("Predictions saved to submission.csv")
    print("Submission shape:", submission.shape)
    print(submission.head())

if __name__ == "__main__":
    generate_predictions()
