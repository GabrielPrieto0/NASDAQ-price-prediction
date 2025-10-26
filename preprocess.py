import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np

def add_threshold_target(df, threshold = 0.005):
    df['Pct_Change'] = (df['Close'].shift(-1) - df['Close']) / df['Close']
    df['Target'] = None
    df.loc[df['Pct_Change'] >= threshold, 'Target'] = 'up'
    df.loc[df['Pct_Change'] <= -threshold, 'Target'] = 'down'
    return df.dropna(subset=['Target']).drop(columns=['Pct_Change'])

def normalize_features(df, feature_cols):
    """
    Applies Min-Max Scaling to selected feature columns.
    Returns the normalized DataFrame and the scaler object.
    """
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df, scaler

def create_sequences(df, feature_cols, window_size=30):
    """
    Converts the DataFrame into a set of sequences for LSTM input.
    Each sample is a sequence of 'window_size' rows of the selected features.
    The label is the 'Target' column following the sequence.
    """
    import numpy as np
    X, y = [], []
    for i in range(len(df) - window_size):
        seq = df[feature_cols].iloc[i:i+window_size].values
        label = str(df['Target'].iloc[i+window_size])
        X.append(seq)
        y.append(label)
    return np.array(X), np.array(y)

def add_moving_averages(df, windows=[20, 50, 200]):
    for window in windows:
        df[f"MA_{window}"] = df['Close'].rolling(window=window).mean()
    return df.dropna()

def add_rsi(df, window=14):
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    return df

def add_macd(df, fast=12, slow=26, signal=9):
    ema_fast = df['Close'].ewm(span=fast, adjust=False).mean()
    ema_slow = df['Close'].ewm(span=slow, adjust=False).mean()
    df['MACD'] = ema_fast - ema_slow
    df['MACD_Signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
    return df

def add_momentum(df, window=5):
    df[f'Momentum_{window}'] = df['Close'] - df['Close'].shift(window)
    return df
def add_atr(df, window=14):
    """
    Average True Range (ATR) measures volatility.
    ATR = rolling mean of True Range over `window` periods.
    True Range = max(high - low, abs(high - prev_close), abs(low - prev_close))
    """
    high_low = df['High'] - df['Low']
    high_close_prev = (df['High'] - df['Close'].shift(1)).abs()
    low_close_prev = (df['Low'] - df['Close'].shift(1)).abs()
    true_range = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    df['ATR'] = true_range.rolling(window=window).mean()
    return df

def add_bollinger_width(df, window=20, num_std=2):
    """
    Bollinger Band width = (upper_band - lower_band) / middle_band
    where bands are computed on 'Close'.
    """
    rolling_mean = df['Close'].rolling(window=window).mean()
    rolling_std = df['Close'].rolling(window=window).std()
    upper = rolling_mean + (rolling_std * num_std)
    lower = rolling_mean - (rolling_std * num_std)
    df['BB_Width'] = (upper - lower) / rolling_mean
    return df

def add_stochastic_oscillator(df, k_window=14, d_window=3):
    low_min = df['Low'].rolling(window=k_window).min()
    high_max = df['High'].rolling(window=k_window).max()
    df['Stoch_%K'] = 100 * (df['Close'] - low_min) / (high_max - low_min)
    df['Stoch_%D'] = df['Stoch_%K'].rolling(window=d_window).mean()
    return df

def add_bollinger_percent(df, window=20, num_std=2):
    m = df['Close'].rolling(window=window).mean()
    s = df['Close'].rolling(window=window).std()
    upper = m + s * num_std
    lower = m - s * num_std
    df['BB_%B'] = (df['Close'] - lower) / (upper - lower)
    return df