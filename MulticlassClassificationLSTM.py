import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report

FILE_PATH = './major_tech_stock_2019_2024.csv' 
LOOKBACK = 90       
PRED_HORIZON = 5    
THRESHOLD = 0.04    
TEST_SIZE = 0.2
TICKERS = ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'TSLA']


print("--- Step 1: Loading Stock Data ---")
df = pd.read_csv(FILE_PATH)
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(['Ticker', 'Date']).set_index('Date')
print(f"Loaded {len(df)} total samples across {df['Ticker'].nunique()} tickers.")

print("--- Loading and Cleaning Sentiment Data ---")

try:
    df_sentiment = pd.read_excel(
        'news_sentiment_data.xlsx', 
        usecols=[0, 1], 
        skiprows=2, 
        header=0 
    )
    
    df_sentiment.columns = ['Date', 'Sentiment_Index']

    # Convert the Date column to datetime objects (using your specified format)
    df_sentiment['Date'] = pd.to_datetime(df_sentiment['Date'], format='%d.%m.%Y')

    df_sentiment = df_sentiment.set_index('Date')[['Sentiment_Index']]

    print("Sentiment Data Head:")
    print(df_sentiment.head())

except Exception as e:
    print(f"Error reading Excel file: {e}. Check skiprows value.")


def get_vix_data(start_date, end_date):
    """Downloads VIX data and calculates VIX Change."""
    VIX_TICKER = '^VIX' 
    print(f"Downloading VIX data from {start_date.strftime('%Y-%m-%d')}...")
    vix_data = yf.download(VIX_TICKER, start=start_date, end=end_date, progress=False)
    
    vix_df = vix_data[['Close']].copy()
    vix_df.columns = ['VIX_Close']
    vix_df['VIX_Change'] = vix_df['VIX_Close'].pct_change() * 100
    
    return vix_df.dropna()

# --- 2. Feature Engineering and Target Creation (Stock Processing) ---
def create_features_and_target(df_group):
    df_group['Log_Return'] = np.log(df_group['Close'] / df_group['Close'].shift(1))
    df_group['Log_Vol'] = np.log(df_group['Volume'] + 1)
    
    # Calculate Technical Indicators (RSI, MACD, SMA_20)
    delta = df_group['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_group['RSI'] = 100 - (100 / (1 + rs))
    
    df_group['MACD'] = df_group['Close'].ewm(span=12, adjust=False).mean() - df_group['Close'].ewm(span=26, adjust=False).mean()
    df_group['SMA_20'] = df_group['Close'].rolling(window=20).mean()
    
    df_group['Future_Close'] = df_group['Close'].shift(-PRED_HORIZON)
    df_group['Return'] = (df_group['Future_Close'] - df_group['Close']) / df_group['Close']
    
    conditions = [(df_group['Return'] > THRESHOLD), (df_group['Return'] < -THRESHOLD)]
    choices = [2, 0] 
    df_group['Target'] = np.select(conditions, choices, default=1)
    
    return df_group.dropna()

# Process data by stock ticker
df_processed = df.groupby('Ticker', group_keys=False).apply(create_features_and_target)


print("--- Step 3: VIX and Sentiment Integration ---")
# Get the min and max date from your stock data for VIX download range
start_date = df_processed.index.min()
end_date = df_processed.index.max()

vix_df = get_vix_data(start_date, end_date)

# 1. Merge VIX features with stock data
df_combined = df_processed.join(vix_df[['VIX_Close', 'VIX_Change']], how='left')

# 2. Merge Sentiment features with stock data (Crucial new step)
df_combined = df_combined.join(df_sentiment, how='left')

# 3. Forward-fill Missing VIX and Sentiment values
df_combined['VIX_Close'].fillna(method='ffill', inplace=True)
df_combined['VIX_Change'].fillna(method='ffill', inplace=True)

# The sentiment index on non-trading days should carry over
df_combined['Sentiment_Index'].fillna(method='ffill', inplace=True)

# Drop any remaining NaNs (usually from the very start of the series)
df_combined.dropna(inplace=True) 


# --- 4. Prepare Final Arrays ---

# SELECT FINAL 8 FEATURE SET (Sentiment_Index added here)
feature_cols = ['Log_Return', 'Log_Vol', 'RSI', 'MACD', 'SMA_20', 
                'VIX_Close', 'VIX_Change', 'Sentiment_Index'] 

data = df_combined[feature_cols].values
targets = df_combined['Target'].values.reshape(-1, 1)

print(f"Total Samples used for modeling after NaN removal: {len(df_combined)}")
print(f"Class Distribution:\n{df_combined['Target'].value_counts()}")
print(f"Final Feature Count: {len(feature_cols)}")


# --- 5. Scaling, Splitting, and Sequencing ---
# Time-Series Split
split_idx = int(len(data) * (1 - TEST_SIZE))
train_data, test_data = data[:split_idx], data[split_idx:]
train_targets, test_targets = targets[:split_idx], targets[split_idx:]

# Scale Features (ONLY ONE TIME)
scaler = MinMaxScaler(feature_range=(0, 1))
train_data_scaled = scaler.fit_transform(train_data)
test_data_scaled = scaler.transform(test_data)

# One-Hot Encode Targets
y_train_encoded = to_categorical(train_targets, num_classes=3)
y_test_encoded = to_categorical(test_targets, num_classes=3)

# Function to create Sliding Window Sequences
def create_sequences(X, y, time_steps=LOOKBACK):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)

X_train, y_train = create_sequences(train_data_scaled, y_train_encoded, LOOKBACK)
X_test, y_test = create_sequences(test_data_scaled, y_test_encoded, LOOKBACK)

print(f"Final Training Shape: {X_train.shape}, {y_train.shape}")
print(f"Features (X_train.shape[2]) should now be 8: {X_train.shape[2]}")


# --- 6. Calculate Class Weights (Balanced Weights) ---
y_integers = np.argmax(y_train, axis=1)

class_weights = class_weight.compute_class_weight(
    class_weight='balanced', 
    classes=np.unique(y_integers), 
    y=y_integers
)
class_weights_dict = dict(enumerate(class_weights))
print(f"Final Class Weights (Balanced, No Manual Boost):\n{class_weights_dict}")

model = Sequential([
    LSTM(units=64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.5),
    LSTM(units=64, return_sequences=False),
    Dropout(0.5),
    Dense(25, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam', 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

print("--- Starting Training with VIX and SENTIMENT Data ---")
history = model.fit(X_train, y_train, 
                    epochs=50, 
                    batch_size=32, 
                    validation_data=(X_test, y_test),
                    callbacks=[early_stop],
                    class_weight=class_weights_dict, 
                    verbose=1)

y_pred_probs = model.predict(X_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

class_names = ['Down (0)', 'Stable (1)', 'Up (2)']
print("\n" + "="*50)
print("Classification Report (Model Evaluation)")
print("="*50)
print(classification_report(y_true_classes, y_pred_classes, target_names=class_names))