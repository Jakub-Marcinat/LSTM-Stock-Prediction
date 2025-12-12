import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2
from sklearn.metrics import classification_report

FILE_PATH = './major_tech_stock_2019_2024.csv' 
LOOKBACK = 90 
PRED_HORIZON = 5
THRESHOLD_RETURN = 0.02 
TEST_SIZE = 0.2 
FINAL_THRESHOLD_PROB = 0.40 
L2_ALPHA = 0.003 


def load_data(file_path):
    print("--- Step 1: Loading Stock Data ---")
    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['Ticker', 'Date']).set_index(['Date', 'Ticker']) 
    return df

def load_sentiment():
    """Loads sentiment data from a known Excel path."""
    try:
        df_sentiment = pd.read_excel(
            'news_sentiment_data.xlsx', 
            usecols=[0, 1], 
            skiprows=2, 
            header=0 
        )
        df_sentiment.columns = ['Date', 'Sentiment_Index']
        df_sentiment['Date'] = pd.to_datetime(df_sentiment['Date'], format='%d.%m.%Y')
        df_sentiment = df_sentiment.set_index('Date')[['Sentiment_Index']]
        print("Sentiment Data loaded successfully.")
        return df_sentiment
    except Exception as e:
        print(f"Warning: Error loading sentiment data: {e}. Using zero placeholder.")
        return None 

def get_vix_data(start_date, end_date):
    VIX_TICKER = '^VIX' 
    print(f"Downloading VIX data...")
    
    try:
        vix_data = yf.download(VIX_TICKER, start=start_date, end=end_date, progress=False)
    except Exception as e:
        print(f"Warning: YFinance download failed for VIX: {e}")
        vix_data = pd.DataFrame()
    
    if vix_data.empty:
        print("Warning: VIX data is empty. Returning blank DataFrame with required columns.")
        return pd.DataFrame(columns=['VIX_Close', 'VIX_Change']).rename_axis('Date')
        
    close_col = 'Close' if 'Close' in vix_data.columns else 'Adj Close'
    
    if close_col not in vix_data.columns:
        print("Warning: Neither 'Close' nor 'Adj Close' found in VIX data. Returning blank DataFrame.")
        return pd.DataFrame(columns=['VIX_Close', 'VIX_Change']).rename_axis('Date')
        
    vix_df = vix_data[[close_col]].copy()
    vix_df.columns = ['VIX_Close']
    vix_df['VIX_Change'] = vix_df['VIX_Close'].pct_change() * 100
    
    return vix_df.dropna().rename_axis('Date')


def create_technical_features(df_group, pred_horizon, threshold_return):
    """Calculates all 8 technical and target features for a single ticker group."""
    df_group['Log_Return'] = np.log(df_group['Close'] / df_group['Close'].shift(1))
    df_group['Log_Vol'] = np.log(df_group['Volume'] + 1)
    
    # RSI (14)
    delta = df_group['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_group['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD (12, 26) & EMA_20
    df_group['MACD'] = df_group['Close'].ewm(span=12, adjust=False).mean() - df_group['Close'].ewm(span=26, adjust=False).mean()
    df_group['EMA_20'] = df_group['Close'].ewm(span=20, adjust=False).mean()

    # ATR (14)
    high_low = df_group['High'] - df_group['Low']
    high_close = np.abs(df_group['High'] - df_group['Close'].shift(1))
    low_close = np.abs(df_group['Low'] - df_group['Close'].shift(1))
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df_group['ATR'] = true_range.rolling(window=14).mean()
    
    # OBV
    obv_change = np.where(df_group['Close'] > df_group['Close'].shift(1), df_group['Volume'], 
                          np.where(df_group['Close'] < df_group['Close'].shift(1), -df_group['Volume'], 0))
    df_group['OBV'] = obv_change.cumsum()

    # Binary Target (Return PRED_HORIZON days ahead)
    df_group['Future_Close'] = df_group['Close'].shift(-pred_horizon)
    df_group['Return'] = (df_group['Future_Close'] - df_group['Close']) / df_group['Close']
    df_group['Target'] = np.where(df_group['Return'] > threshold_return, 1, 0)
    
    return df_group


def prepare_data_pipeline(df, pred_horizon, threshold_return):
    """Runs all feature creation and data integration steps using MultiIndex safety."""
    print("--- Step 2: Feature Engineering (Technical and Target) ---")
    
    df_processed = df.groupby(level='Ticker', group_keys=False).apply(
        lambda x: create_technical_features(x, pred_horizon, threshold_return)
    )
    
    print("--- Step 2.5: Calculating Relative Strength ---")
    
    sector_avg_return = df_processed.groupby(level='Date')['Log_Return'].mean().rename('Sector_Avg_Return')

    df_processed = df_processed.reset_index(level='Ticker') 
    
    df_processed = pd.merge(
        df_processed, 
        sector_avg_return.to_frame(), 
        left_index=True, 
        right_index=True, 
        how='left'
    )
    
    df_processed['Relative_Strength'] = df_processed['Log_Return'] - df_processed['Sector_Avg_Return']
    
    df_processed = df_processed.set_index('Ticker', append=True)
    df_processed.index.names = ['Date', 'Ticker']

    print("--- Step 3: External Data Integration (VIX & Sentiment) ---")
    
    start_date, end_date = df_processed.index.get_level_values('Date').min(), df_processed.index.get_level_values('Date').max()
    vix_df = get_vix_data(start_date, end_date)
    df_sentiment = load_sentiment()
    
    df_combined = df_processed.reset_index()

    df_combined = pd.merge(df_combined, vix_df[['VIX_Close', 'VIX_Change']], on='Date', how='left')
    
    if df_sentiment is not None:
         df_combined = pd.merge(df_combined, df_sentiment, on='Date', how='left')
    else: 
         df_combined['Sentiment_Index'] = 0.0

    df_combined = df_combined.set_index(['Date', 'Ticker'])

    df_combined[['VIX_Close', 'VIX_Change', 'Sentiment_Index']] = \
        df_combined[['VIX_Close', 'VIX_Change', 'Sentiment_Index']].fillna(method='ffill')
    
    df_combined.dropna(inplace=True) 

    if df_combined.empty:
        print("\n[CRITICAL ERROR] The combined and cleaned DataFrame is empty. Cannot proceed.")
        print("Check VIX download dates, Sentiment file, and initial stock data quality.")
        return None, None 

    print(f"Data ready for modeling. Total samples: {len(df_combined)}")

    feature_cols = ['Log_Return', 'Log_Vol', 'RSI', 'MACD', 'EMA_20', 
                    'ATR', 'OBV', 'VIX_Close', 'VIX_Change', 'Sentiment_Index', 
                    'Relative_Strength'] 
    
    return df_combined[feature_cols].values, df_combined['Target'].values.reshape(-1, 1)

def create_sequences(X, y, time_steps):
    """Creates the sliding window sequences for LSTM input."""
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)


def build_lstm_model(input_shape, l2_alpha):
    """Constructs the final 2-layer LSTM model with regularization."""
    model = Sequential([
        LSTM(units=64, return_sequences=True, 
             kernel_regularizer=l2(l2_alpha), 
             input_shape=input_shape),
        Dropout(0.6), 
        LSTM(units=64, return_sequences=False, 
             kernel_regularizer=l2(l2_alpha)), 
        Dropout(0.6), 
        Dense(25, activation='relu', kernel_regularizer=l2(l2_alpha)),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model


def plot_training_history(history):
    """Visualizes training and validation loss."""
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training Loss', color='blue')
    plt.plot(history.history['val_loss'], label='Validation Loss', color='red')
    plt.title('Model Loss History')
    plt.ylabel('Loss (Categorical Crossentropy)')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_probability_distribution(up_probs, y_true_classes, threshold):
    """Visualizes the predicted probability distribution for Class 1. 

[Image of probability distribution of two classes]
"""
    
    probs_up = up_probs[y_true_classes == 1]
    probs_down = up_probs[y_true_classes == 0]

    plt.figure(figsize=(10, 6))
    plt.hist(probs_up, bins=30, alpha=0.7, label='True Up (Class 1)', color='green')
    plt.hist(probs_down, bins=30, alpha=0.7, label='True Flat/Down (Class 0)', color='red')
    
    plt.axvline(threshold, color='black', linestyle='--', linewidth=2, 
                label=f'Production Threshold ({threshold:.2f})')
    
    plt.title('Predicted Probability Distribution of "Up" Signal (Class 1)')
    plt.xlabel('Predicted Probability of Upward Move (P(Up))')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(axis='y', alpha=0.5)
    plt.show()


if __name__ == '__main__':
    
    df = load_data(FILE_PATH)
    data_values, targets = prepare_data_pipeline(df, PRED_HORIZON, THRESHOLD_RETURN)
    
    if data_values is None:
        print("\nExiting script due to critical data preparation error.")
        exit()
    
    split_idx = int(len(data_values) * (1 - TEST_SIZE))
    train_data, test_data = data_values[:split_idx], data_values[split_idx:]
    train_targets, test_targets = targets[:split_idx], targets[split_idx:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_scaled = scaler.fit_transform(train_data)
    X_test_scaled = scaler.transform(test_data)

    y_train_encoded = to_categorical(train_targets, num_classes=2)
    y_test_encoded = to_categorical(test_targets, num_classes=2)

    X_train, y_train = create_sequences(X_train_scaled, y_train_encoded, LOOKBACK)
    X_test, y_test = create_sequences(X_test_scaled, y_test_encoded, LOOKBACK)

    print(f"\nFinal Training Shape: {X_train.shape}, {y_train.shape}")
    print(f"Final Test Shape: {X_test.shape}, {y_test.shape}")
    
    # --- CALCULATE CLASS WEIGHTS ---
    # We use the counts from the full target set, but calculate the weights based on the TRAINING set
    train_counts = np.bincount(train_targets.flatten())
    total_train_samples = len(train_targets)
    
    # Class weights formula: Total Samples / (Number of Classes * Class Count)
    class_weight = {
        0: total_train_samples / (2 * train_counts[0]), # Weight for Flat/Down (0)
        1: total_train_samples / (2 * train_counts[1])  # Weight for Up (1) - will be slightly higher
    }
    
    print(f"\nCalculated Class Weights: {class_weight}")

    # 7. Model Building and Training
    model = build_lstm_model((X_train.shape[1], X_train.shape[2]), L2_ALPHA)
    model.summary()
    
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    print("\n--- Starting Final Training Run with Class Weights ---")
    history = model.fit(X_train, y_train, 
                        epochs=50, 
                        batch_size=32, 
                        validation_data=(X_test, y_test),
                        callbacks=[early_stop],
                        class_weight=class_weight, 
                        verbose=1)

    
    plot_training_history(history)
    
    y_pred_probs = model.predict(X_test)
    up_probs = y_pred_probs[:, 1]
    y_true_classes = np.argmax(y_test, axis=1)

    final_y_pred_classes = (up_probs > FINAL_THRESHOLD_PROB).astype(int)
    class_names = ['Flat/Down (0)', 'Up (1)'] 

    print("\n" + "="*65)
    print(f"CLASSIFICATION REPORT (FINAL PRODUCTION MODEL @ THRESHOLD {FINAL_THRESHOLD_PROB:.2f})")
    print("="*65)
    print(classification_report(y_true_classes, final_y_pred_classes, target_names=class_names, zero_division=0))

    plot_probability_distribution(up_probs, y_true_classes, FINAL_THRESHOLD_PROB)
    
    # 9. Save Arrays for Benchmarking
    np.save('X_train_seq.npy', X_train)
    np.save('X_test_seq.npy', X_test)
    np.save('y_train_encoded.npy', y_train) 
    np.save('y_test_encoded.npy', y_test)
    print("\n[SUCCESS] Saved sequenced data arrays for benchmarking.")