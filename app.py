import os
import streamlit as st
from PIL import Image

st.title("🌍 Earthquake Analysis Dashboard")

# Button to open folder
if st.button("Open Graphs Folder"):
    os.startfile("output_graphs")

graphs = [
    "earthquake_map.png",
    "ann_training_loss.png",
    "lstm_training_loss.png",
    "cnn_lstm_loss.png",
    "risk_distribution.png",
    "accuracy_comparison.png"
]

for g in graphs:
    path = f"output_graphs/{g}"
    if os.path.exists(path):
        st.image(Image.open(path), caption=g)
    else:
        st.warning(f"⚠️ {g} not found. Please run its model file.")
