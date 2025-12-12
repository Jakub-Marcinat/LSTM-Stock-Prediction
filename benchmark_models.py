import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

FINAL_THRESHOLD = 0.35
LOOKBACK = 90
N_FEATURES = 11


def load_and_prepare_data():
    """Loads sequenced data and flattens it for traditional models."""
    try:
        X_train_seq = np.load('X_train_seq.npy')
        X_test_seq = np.load('X_test_seq.npy')
        y_train_encoded = np.load('y_train_encoded.npy')
        y_test_encoded = np.load('y_test_encoded.npy')
        
    except FileNotFoundError as e:
        print(f"Error: Required file not found: {e}. Ensure your main LSTM script ran and saved all arrays.")
        return None, None, None, None 

    # Reshape X from (samples, lookback, features) to (samples, lookback * features)
    X_train_flat = X_train_seq.reshape(X_train_seq.shape[0], -1)
    X_test_flat = X_test_seq.reshape(X_test_seq.shape[0], -1)
    
    # Decode y from one-hot encoded back to simple labels (0 or 1)
    y_train_labels = np.argmax(y_train_encoded, axis=1)
    y_test_labels = np.argmax(y_test_encoded, axis=1)
    
    return X_train_flat, X_test_flat, y_train_labels, y_test_labels


def train_and_evaluate_logistic_regression(X_train, X_test, y_train, y_test):
    """Trains and evaluates Logistic Regression."""
    print("\n" + "--- TRAINING LOGISTIC REGRESSION ---")
    log_model = LogisticRegression(solver='liblinear', max_iter=1000, random_state=42)
    log_model.fit(X_train, y_train)

    y_pred_log = log_model.predict(X_test)
    
    print("\n" + "="*50)
    print("Classification Report: Logistic Regression")
    print("="*50)
    print(classification_report(y_test, y_pred_log, target_names=['Flat/Down (0)', 'Up (1)'], zero_division=0))


def train_and_evaluate_random_forest(X_train, X_test, y_train, y_test):
    """Trains and evaluates Random Forest Classifier."""
    print("\n" + "--- TRAINING RANDOM FOREST ---")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    y_pred_rf = rf_model.predict(X_test)
    
    print("\n" + "="*50)
    print("Classification Report: Random Forest")
    print("="*50)
    print(classification_report(y_test, y_pred_rf, target_names=['Flat/Down (0)', 'Up (1)'], zero_division=0))



if __name__ == '__main__':
    X_train_flat, X_test_flat, y_train_labels, y_test_labels = load_and_prepare_data()

    if X_train_flat is not None:
        print(f"\nBenchmark Test Set Size: {X_test_flat.shape[0]} samples (Features: {X_test_flat.shape[1]})")
        
        train_and_evaluate_logistic_regression(X_train_flat, X_test_flat, y_train_labels, y_test_labels)
        
        train_and_evaluate_random_forest(X_train_flat, X_test_flat, y_train_labels, y_test_labels)
    