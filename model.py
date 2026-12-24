import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


def train_lstm_model(prices, lookback=60, epochs=20):
    """Train an LSTM on earlier observations and evaluate on later observations."""
    prices = np.asarray(prices, dtype=np.float32).reshape(-1, 1)

    if len(prices) <= lookback + 20:
        raise ValueError("Not enough data for the selected lookback window.")

    split = int(len(prices) * 0.80)
    if split <= lookback or len(prices) - split < 10:
        raise ValueError("Not enough training or test observations.")

    # Fit scaler only on the training period to avoid test-data leakage.
    scaler = MinMaxScaler()
    scaler.fit(prices[:split])
    scaled = scaler.transform(prices)

    X_train, y_train, X_test, y_test = [], [], [], []
    for i in range(lookback, len(scaled)):
        x_seq, target = scaled[i-lookback:i], scaled[i]
        if i < split:
            X_train.append(x_seq)
            y_train.append(target)
        else:
            # Test sequences may use preceding historical observations,
            # but their target values are never used to fit the model.
            X_test.append(x_seq)
            y_test.append(target)

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float32)

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Could not create sequences. Try a longer history.")

    model = Sequential([
        Input(shape=(lookback, 1)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")

    early_stop = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.1,
        shuffle=False,
        callbacks=[early_stop],
        verbose=0,
    )

    pred_scaled = model.predict(X_test, verbose=0)
    predictions = scaler.inverse_transform(pred_scaled).ravel()
    actual = scaler.inverse_transform(y_test).ravel()

    mae = float(mean_absolute_error(actual, predictions))
    rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
    r2 = float(r2_score(actual, predictions)) if len(actual) > 1 else float("nan")

    latest = scaled[-lookback:].reshape(1, lookback, 1)
    next_scaled = model.predict(latest, verbose=0)
    next_prediction = float(scaler.inverse_transform(next_scaled)[0, 0])

    return {
        "model": model,
        "scaler": scaler,
        "predictions": predictions,
        "actual": actual,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "next_prediction": next_prediction,
        "history": history.history,
        "test_size": len(X_test),
    }
