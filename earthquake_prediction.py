# ---------------------------------------
# Improved Earthquake Prediction Model
# ---------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# ---------------------------------------
# Load Dataset (Whitespace separated)
# ---------------------------------------
data = pd.read_csv("earthquake.csv", delim_whitespace=True)

data.columns = [
    "Date", "Time", "Latitude", "Longitude", "Depth",
    "Magnitude", "Magt", "Nst", "Gap", "Clo", "RMS", "SRC", "EventID"
]

# ---------------------------------------
# Data Cleaning
# ---------------------------------------
data = data.dropna()
data = data[data["Magnitude"] > 0]

# ---------------------------------------
# Feature Engineering (Time)
# ---------------------------------------
data["Timestamp"] = pd.to_datetime(
    data["Date"] + " " + data["Time"],
    errors="coerce"
)

data["Timestamp"] = data["Timestamp"].astype("int64") // 10**9

# ---------------------------------------
# Feature Selection
# ---------------------------------------
X = data[["Latitude", "Longitude", "Depth", "Timestamp"]]
y = data["Magnitude"].values.reshape(-1, 1)

# ---------------------------------------
# Scale Target
# ---------------------------------------
y_scaler = MinMaxScaler()
y = y_scaler.fit_transform(y)

# ---------------------------------------
# Train-Test Split
# ---------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------
# Feature Scaling
# ---------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------------------
# Build Improved ANN
# ---------------------------------------
model = Sequential()
model.add(Dense(64, activation="relu", input_shape=(4,)))
model.add(Dense(32, activation="relu"))
model.add(Dense(16, activation="relu"))
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

model.summary()

# ---------------------------------------
# Train Model
# ---------------------------------------
history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.2
)

# ---------------------------------------
# Evaluate Model
# ---------------------------------------
predictions = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, predictions))
print("\nRMSE:", rmse)

# ---------------------------------------
# Plot Training Performance
# ---------------------------------------
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Improved ANN Performance")
plt.legend()
plt.show()
