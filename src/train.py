import pandas as pd
import joblib
import os
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from .preprocessing import clean_and_feature_engineer

def hyperparameter_tuning(X_train, y_train):
    """
    Search for the best model parameters to maximize R2 score.
    """
    param_grid = {
        'max_depth': [6, 10,],
        'learning_rate': [0.01, 0.05],
        'n_estimators': [1000, 2000, 3000],
        'subsample': [0.8, 0.9]
    }
    
    xgb = XGBRegressor(tree_method='hist', random_state=42, objective='reg:squarederror')
    
    # Using 5-fold Cross Validation
    grid_search = GridSearchCV(
        estimator=xgb, 
        param_grid=param_grid, 
        cv=5, 
        scoring='r2', 
        verbose=3,
        n_jobs=-1
    )
    
    print("Starting Grid Search... (This may take several minutes)")
    grid_search.fit(X_train, y_train)
    print(f"Best Params Found: {grid_search.best_params_}")
    return grid_search.best_estimator_

def train():
    # Load and Engineer Features
    print("Loading data and engineering signals...")
    df = clean_and_feature_engineer('data/dataset.csv')

    # Select Optimized Features
    features = ['log_vol', 'log_mcap', 'daily_range', 'rsi', 'bb_width', 
                'vol_7d_avg', 'vol_momentum', 'returns']
    
    X = df[features]
    y = df['target_volatility']

    # Scale Features (Crucial for consistent R2 improvement)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Run Hyperparameter Tuning
    model = hyperparameter_tuning(X_train, y_train)

    # Final Evaluation
    predictions = model.predict(X_test)
    final_r2 = r2_score(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions, squared=False)

    print(f"\n--- Final Model Performance ---")
    print(f"Improved R2 Score: {final_r2:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # Save Artifacts
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/volatility_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(features, 'models/feature_names.pkl')
    print("Model and Scaler saved successfully.")

if __name__ == "__main__":
    train()