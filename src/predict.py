import joblib
import numpy as np

def make_prediction(raw_features):
    """
    raw_features: list of engineered values from app.py
    """
    model = joblib.load('models/volatility_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    
    # Apply the same scaling used in training
    scaled_input = scaler.transform(np.array(raw_features).reshape(1, -1))
    
    prediction = model.predict(scaled_input)
    return prediction[0]