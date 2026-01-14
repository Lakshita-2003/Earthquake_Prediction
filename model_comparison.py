import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data = pd.read_csv("earthquake.csv", delim_whitespace=True)
data.columns = ["Date","Time","Lat","Lon","Depth","Mag","Magt","Nst","Gap","Clo","RMS","SRC","ID"]

X = data[["Lat","Lon","Depth"]]
y = data["Mag"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ANN
ann = Sequential()
ann.add(Dense(32, activation="relu", input_shape=(3,)))
ann.add(Dense(16, activation="relu"))
ann.add(Dense(1))
ann.compile(optimizer="adam", loss="mse")
ann.fit(X_train, y_train, epochs=30, verbose=0)

ann_pred = ann.predict(X_test)

# Random Forest
rf = RandomForestRegressor(n_estimators=100)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("ANN RMSE:", np.sqrt(mean_squared_error(y_test, ann_pred)))
print("RF RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
