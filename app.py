import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# Set page layout
st.set_page_config(page_title="Crypto Volatility Predictor", layout="wide")
st.title("📊 Cryptocurrency Volatility Prediction Dashboard")

# Load Model, Scaler, and Data
@st.cache_resource
def load_assets():
    model = joblib.load('models/volatility_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    # Use the same feature names used in src/train.py
    feature_names = ['log_vol', 'log_mcap', 'daily_range', 'rsi', 'bb_width', 
                     'vol_7d_avg', 'vol_momentum', 'returns']
    
    df = pd.read_csv('data/dataset.csv')
    df['date'] = pd.to_datetime(df['date'])
    df['daily_range'] = (df['high'] - df['low']) / (df['close'] + 1e-9)
    return model, scaler, feature_names, df

try:
    model, scaler, feature_names, df_hist = load_assets()
except Exception as e:
    st.error("Assets missing. Please run 'python -m src.train' first.")
    st.stop()

# Sidebar Selection
crypto_list = sorted(df_hist['crypto_name'].unique())
selected_crypto = st.sidebar.selectbox("Choose Cryptocurrency", crypto_list)

# Get historical context
history = df_hist[df_hist['crypto_name'] == selected_crypto].sort_values('date')
last_entry = history.iloc[-1]

st.info(f"Analyzing **{selected_crypto}**. Latest historical close: ${last_entry['close']:.2f}")

# User Input Fields
with st.container():
    col1, col2, col3 = st.columns(3)
    with col1:
        open_p = st.number_input("Open Price ($)", value=float(last_entry['open']))
        high_p = st.number_input("High Price ($)", value=float(last_entry['high']))
    with col2:
        low_p = st.number_input("Low Price ($)", value=float(last_entry['low']))
        close_p = st.number_input("Close Price ($)", value=float(last_entry['close']))
    with col3:
        vol = st.number_input("Volume (USD)", value=float(last_entry['volume']))
        m_cap = st.number_input("Market Cap (USD)", value=float(last_entry['marketCap']))

# Feature Engineering Logic
def get_live_features():
    current_range = (high_p - low_p) / (close_p + 1e-9)
    log_vol = np.log1p(vol)
    log_mcap = np.log1p(m_cap)
    
    # RSI Calculation
    closes = pd.concat([history['close'], pd.Series([close_p])])
    delta = closes.diff()
    gain = (delta.where(delta > 0, 0)).tail(14).mean()
    loss = (-delta.where(delta < 0, 0)).tail(14).mean()
    rs = gain / (loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    
    # Bollinger Band Width
    recent_closes = closes.tail(20)
    bb_width = (recent_closes.std() * 4) / (recent_closes.mean() + 1e-9)
    
    # Volatility Momentum
    ranges = pd.concat([history['daily_range'], pd.Series([current_range])])
    vol_7d = ranges.tail(7).mean()
    vol_30d = ranges.tail(30).mean()
    vol_momentum = vol_7d / (vol_30d + 1e-9)
    
    # Returns
    daily_return = (close_p - last_entry['close']) / (last_entry['close'] + 1e-9)
    
    # Return as a list in the specific order
    return [log_vol, log_mcap, current_range, rsi, bb_width, vol_7d, vol_momentum, daily_return]

# Prediction Execution
if st.button("Generate Forecast"):
    live_features = get_live_features()
    
    # FIX: Convert to DataFrame with feature names to avoid UserWarning
    input_df = pd.DataFrame([live_features], columns=feature_names)
    
    # Scale features
    scaled_features = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(scaled_features)[0]
    
    st.markdown("---")
    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.metric("Predicted Volatility Index", f"{prediction:.4f}")
    with res_col2:
        if prediction > 0.05:
            st.error("🔴 HIGH VOLATILITY EXPECTED")
        elif prediction > 0.02:
            st.warning("🟡 MODERATE VOLATILITY")
        else:
            st.success("🟢 LOW VOLATILITY")

st.sidebar.markdown("---")
st.sidebar.write("Developed for Crypto Volatility Prediction Project")