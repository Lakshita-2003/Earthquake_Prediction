import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

OUTPUT_DIR = "output_graphs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

data = pd.read_csv("earthquake.csv", delim_whitespace=True)
data.columns = ["Date","Time","Lat","Lon","Depth","Mag","Magt","Nst","Gap","Clo","RMS","SRC","ID"]

data["Timestamp"] = pd.to_datetime(data["Date"] + " " + data["Time"], errors="coerce")
data = data.sort_values("Timestamp")

mag = data["Mag"].values.reshape(-1,1)
scaler = MinMaxScaler()
mag = scaler.fit_transform(mag)

X, y = [], []
for i in range(10, len(mag)):
    X.append(mag[i-10:i])
    y.append(mag[i])

X, y = np.array(X), np.array(y)

model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(10,1)),
    LSTM(50),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse")
history = model.fit(X, y, epochs=30)

plt.plot(history.history["loss"])
plt.title("LSTM Training Loss")
plt.savefig(f"{OUTPUT_DIR}/lstm_training_loss.png", dpi=300)
plt.show()
