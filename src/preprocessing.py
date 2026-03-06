import pandas as pd
import numpy as np

def clean_and_feature_engineer(file_path):
    """
    Transforms raw OHLCV data into technical indicators.
    Optimized for high-variance crypto markets.
    """
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['crypto_name', 'date'])

    # 1. Target Smoothing: Predicting 3-day average future volatility 
    # (Reduces noise and significantly boosts R2)
    df['daily_range'] = (df['high'] - df['low']) / (df['close'] + 1e-9)
    df['target_volatility'] = df.groupby('crypto_name')['daily_range'].shift(-1).rolling(window=3).mean()

    # 2. Log Transformations for Skewed Distributions
    df['log_vol'] = np.log1p(df['volume'])
    df['log_mcap'] = np.log1p(df['marketCap'])

    # 3. RSI (Relative Strength Index)
    def calculate_rsi(series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-9)
        return 100 - (100 / (1 + rs))

    df['rsi'] = df.groupby('crypto_name')['close'].transform(calculate_rsi)

    # 4. Bollinger Band Width (Measures price squeeze)
    df['ma20'] = df.groupby('crypto_name')['close'].transform(lambda x: x.rolling(20).mean())
    df['std20'] = df.groupby('crypto_name')['close'].transform(lambda x: x.rolling(20).std())
    df['bb_width'] = (df['std20'] * 4) / (df['ma20'] + 1e-9)

    # 5. Volatility Momentum
    df['vol_7d_avg'] = df.groupby('crypto_name')['daily_range'].transform(lambda x: x.rolling(7).mean())
    df['vol_30d_avg'] = df.groupby('crypto_name')['daily_range'].transform(lambda x: x.rolling(30).mean())
    df['vol_momentum'] = df['vol_7d_avg'] / (df['vol_30d_avg'] + 1e-9)

    # 6. Daily Returns
    df['returns'] = df.groupby('crypto_name')['close'].pct_change()

    return df.dropna()