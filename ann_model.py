import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

OUTPUT_DIR = "output_graphs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

data = pd.read_csv("earthquake.csv", delim_whitespace=True)
data.columns = ["Date","Time","Lat","Lon","Depth","Mag","Magt","Nst","Gap","Clo","RMS","SRC","ID"]

X = data[["Lat","Lon","Depth"]]
y = data["Mag"]

# Earthquake Map
plt.scatter(data["Lon"], data["Lat"], c=data["Mag"], cmap="hot")
plt.colorbar(label="Magnitude")
plt.title("Earthquake Distribution")
plt.savefig(f"{OUTPUT_DIR}/earthquake_map.png", dpi=300)
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential([
    Dense(32, activation="relu", input_shape=(3,)),
    Dense(16, activation="relu"),
    Dense(1)
])
model.compile(optimizer="adam", loss="mse")

history = model.fit(X_train, y_train, epochs=30, validation_split=0.2)

# Training loss graph
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend()
plt.title("ANN Training Loss")
plt.savefig(f"{OUTPUT_DIR}/ann_training_loss.png", dpi=300)
plt.show()
