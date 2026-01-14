import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

OUTPUT_DIR = "output_graphs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

data = pd.read_csv("earthquake.csv", delim_whitespace=True)
data.columns = ["Date","Time","Lat","Lon","Depth","Mag","Magt","Nst","Gap","Clo","RMS","SRC","ID"]

X = data[["Lat","Lon","Depth"]]
y = data["Mag"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

ann = Sequential([
    Dense(32, activation="relu", input_shape=(3,)),
    Dense(16, activation="relu"),
    Dense(1)
])
ann.compile(optimizer="adam", loss="mse")
ann.fit(X_train, y_train, epochs=30, verbose=0)

ann_rmse = np.sqrt(mean_squared_error(y_test, ann.predict(X_test)))

rf = RandomForestRegressor(n_estimators=100)
rf.fit(X_train, y_train)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf.predict(X_test)))

plt.bar(["ANN", "Random Forest"], [ann_rmse, rf_rmse])
plt.ylabel("RMSE")
plt.title("Model Accuracy Comparison")
plt.savefig(f"{OUTPUT_DIR}/accuracy_comparison.png", dpi=300)
plt.show()
