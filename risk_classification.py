import os
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT_DIR = "output_graphs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

data = pd.read_csv("earthquake.csv", delim_whitespace=True)
data.columns = ["Date","Time","Lat","Lon","Depth","Mag","Magt","Nst","Gap","Clo","RMS","SRC","ID"]

def risk(m):
    if m < 4:
        return "Low"
    elif m < 6:
        return "Medium"
    else:
        return "High"

data["Risk"] = data["Mag"].apply(risk)

counts = data["Risk"].value_counts()

counts.plot(kind="bar", title="Earthquake Risk Levels")
plt.savefig(f"{OUTPUT_DIR}/risk_distribution.png", dpi=300)
plt.show()
