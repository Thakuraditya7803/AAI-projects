-m pip install yfinance

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# 1. Download Live Stock Data

stock_symbol = "RELIANCE.NS"   # Example: Reliance stock from NSE
start_date = "2015-01-01"
end_date = pd.Timestamp.today().strftime("%Y-%m-%d")  # Use today's date for live data

data = yf.download(stock_symbol, start=start_date, end=end_date)

print(data.head())
print(data.tail())


# 2. Use Closing Price

close_prices = data[["Close"]]

plt.figure(figsize=(12, 6))
plt.plot(close_prices)
plt.title(f"{stock_symbol} Closing Price")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.show()


# 3. Scale the Data

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)


# 4. Create Training Sequences

def create_sequences(data, time_step=60):
    X = []
    y = []

    for i in range(time_step, len(data)):
        X.append(data[i-time_step:i, 0])
        y.append(data[i, 0])

    return np.array(X), np.array(y)


time_step = 60

X, y = create_sequences(scaled_data, time_step)

# Reshape X for LSTM: samples, time steps, features
X = X.reshape(X.shape[0], X.shape[1], 1)

print("X shape:", X.shape)
print("y shape:", y.shape)


# 5. Train-Test Split

train_size = int(len(X) * 0.8)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# 6. Build LSTM Model

model = Sequential()

model.add(LSTM(units=50, return_sequences=True, input_shape=(time_step, 1)))
model.add(Dropout(0.2))

model.add(LSTM(units=50, return_sequences=True))
model.add(Dropout(0.2))

model.add(LSTM(units=50))
model.add(Dropout(0.2))

model.add(Dense(units=1))

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

model.summary()


# 7. Train the Model

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)


# 8. Plot Training Loss

plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()


# 9. Make Predictions

predicted_prices = model.predict(X_test)

# Convert scaled values back to original stock prices
predicted_prices = scaler.inverse_transform(predicted_prices)
actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))


# 10. Visualize Actual vs Predicted

plt.figure(figsize=(12, 6))
plt.plot(actual_prices, color="blue", label="Actual Price")
plt.plot(predicted_prices, color="red", label="Predicted Price")
plt.title(f"{stock_symbol} Stock Price Prediction using LSTM")
plt.xlabel("Time")
plt.ylabel("Stock Price")
plt.legend()
plt.show()


# 11. Predict Next Day Price

last_60_days = scaled_data[-60:]
last_60_days = last_60_days.reshape(1, time_step, 1)

next_day_prediction = model.predict(last_60_days)
next_day_price = scaler.inverse_transform(next_day_prediction)

print(f"Predicted next day closing price for {stock_symbol}: {next_day_price[0][0]:.2f}")