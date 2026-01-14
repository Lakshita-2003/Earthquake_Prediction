# 🌍 Earthquake Prediction & Analysis System

An end-to-end Machine Learning project that analyzes historical earthquake data, compares multiple models, and visualizes results using saved graphs and a Streamlit dashboard.

---

## 📌 Project Overview

Earthquake prediction is a challenging problem in environmental studies.  
This project uses Machine Learning and Deep Learning models to analyze earthquake data and predict patterns based on geographical and depth features.

The system:
- Trains multiple ML/DL models
- Saves output graphs automatically
- Displays results in an interactive Streamlit dashboard

---

## 📂 Project Structure

Earthquake_Prediction/
│
├── earthquake.csv
├── earthquake_prediction.py
├── ann_model.py
├── lstm_model.py
├── cnn_lstm_model.py
├── risk_classification.py
├── accuracy_comparison.py
├── model_comparison.py
├── app.py
│
├── output_graphs/
│ ├── earthquake_map.png
│ ├── ann_training_loss.png
│ ├── lstm_training_loss.png
│ ├── cnn_lstm_loss.png
│ ├── risk_distribution.png
│ └── accuracy_comparison.png
│
├── README.md
└── .gitignore

yaml
Copy code

---

## 🧠 Models Implemented

- Artificial Neural Network (ANN)
- Long Short-Term Memory (LSTM)
- CNN + LSTM Hybrid Model
- Random Forest (for comparison)
- Earthquake Risk Classification (Low / Medium / High)

---

## 📊 Features

- Automatic graph saving in `output_graphs/`
- Accuracy comparison between models
- Earthquake frequency visualization
- Risk-level classification
- Interactive Streamlit dashboard
- Safe handling of missing graphs

---

## 🛠️ Technologies Used

- Python 3.10+
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Streamlit

---

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies
```bash
pip install numpy pandas matplotlib scikit-learn tensorflow streamlit pillow
2️⃣ Run Models (to generate graphs)
bash
Copy code
python ann_model.py
python lstm_model.py
python cnn_lstm_model.py
python risk_classification.py
python accuracy_comparison.py
Graphs will be saved automatically in:

Copy code
output_graphs/
3️⃣ Run Streamlit Dashboard
bash
Copy code
python -m streamlit run app.py
Open browser:

arduino
Copy code
http://localhost:8501
📈 Output
Training loss graphs

Model accuracy comparison graph

Earthquake location map

Risk distribution chart

All outputs are stored as images for reporting and reproducibility.

👩‍💻 Author
Lakshita Sharma
Computer Science & Engineering Student

📄 License
This project is for educational purposes.