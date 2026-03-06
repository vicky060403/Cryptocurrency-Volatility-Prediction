# Cryptocurrency Volatility Prediction
A machine learning pipeline using XGBoost to forecast market volatility.

## Setup Instructions
1. Create environment: `python -m venv venv`
2. Activate: `source venv/bin/activate` (Mac/Linux) or `.\venv\Scripts\activate` (Windows)
3. Install: `pip install -r requirements.txt`

## Execution
1. **Train Model:** `python -m src.train`
   - This creates the optimized model in the `/models` folder.
2. **Run Dashboard:** `streamlit run app.py`