import os

# Define the structure
folders = [
    'dataset',
    'models',
    'backend',
    'frontend',
    'training'
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

# Define file contents
files = {
    "requirements.txt": """flask
streamlit
pandas
numpy
scikit-learn
joblib
requests
matplotlib
seaborn""",

    "training/train_diabetes.py": """import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DPF', 'Age', 'Outcome']
data = pd.read_csv(url, names=columns)
X = data.drop('Outcome', axis=1)
y = data['Outcome']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)
joblib.dump(model, 'models/diabetes_model.pkl')
joblib.dump(scaler, 'models/diabetes_scaler.pkl')
print("Diabetes Model Trained Successfully!")
""",

    "training/train_heart.py": """import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

url = "https://raw.githubusercontent.com/ammarranees/Heart-Disease-Prediction/master/heart.csv"
data = pd.read_csv(url)
X = data.drop('target', axis=1)
y = data['target']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)
joblib.dump(model, 'models/heart_model.pkl')
joblib.dump(scaler, 'models/heart_scaler.pkl')
print("Heart Disease Model Trained Successfully!")
""",

    "training/train_liver.py": """import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

url = "https://raw.githubusercontent.com/kumar-shubham-07/Liver-Disease-Prediction/master/indian_liver_patient.csv"
data = pd.read_csv(url)
data['Gender'] = data['Gender'].map({'Male': 1, 'Female': 0})
data.fillna(data.mean(), inplace=True)
X = data.drop('Dataset', axis=1)
y = data['Dataset'].map({1: 1, 2: 0})
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)
joblib.dump(model, 'models/liver_model.pkl')
joblib.dump(scaler, 'models/liver_scaler.pkl')
print("Liver Disease Model Trained Successfully!")
""",

    "backend/app.py": """from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load Models
models = {
    'diabetes': joblib.load('models/diabetes_model.pkl'),
    'heart': joblib.load('models/heart_model.pkl'),
    'liver': joblib.load('models/liver_model.pkl')
}
scalers = {
    'diabetes': joblib.load('models/diabetes_scaler.pkl'),
    'heart': joblib.load('models/heart_scaler.pkl'),
    'liver': joblib.load('models/liver_scaler.pkl')
}

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    d_type = data['type']
    features = np.array(data['features']).reshape(1, -1)
    scaled_features = scalers[d_type].transform(features)
    prob = models[d_type].predict_proba(scaled_features)[0][1]
    return jsonify({'probability': float(prob)})

if __name__ == '__main__':
    app.run(port=5000)
""",

    "frontend/streamlit_app.py": """import streamlit as st
import requests
import matplotlib.pyplot as plt

st.set_page_config(page_title="HealthPredict AI", layout="wide")
st.title("🩺 Early Disease Prediction System")

disease = st.sidebar.selectbox("Select Disease", ["Diabetes", "Heart Disease", "Liver Disease"])

with st.form("input_form"):
    inputs = []
    if disease == "Diabetes":
        inputs = [st.number_input("Pregnancies", 0, 20), st.number_input("Glucose", 0, 300), 
                  st.number_input("BP", 0, 200), st.number_input("Skin", 0, 100),
                  st.number_input("Insulin", 0, 900), st.number_input("BMI", 0.0, 70.0),
                  st.number_input("DPF", 0.0, 3.0), st.number_input("Age", 1, 120)]
        path = "diabetes"
    elif disease == "Heart Disease":
        inputs = [st.number_input("Age", 1, 100), st.selectbox("Sex (1=M, 0=F)", [1,0]), st.selectbox("Chest Pain (0-3)", [0,1,2,3]),
                  st.number_input("BP", 50, 200), st.number_input("Chol", 100, 500), st.selectbox("FBS > 120 (1=T, 0=F)", [0,1]),
                  st.selectbox("ECG (0-2)", [0,1,2]), st.number_input("Max Heart Rate", 50, 220), st.selectbox("Exercise Angina (1=Y, 0=N)", [0,1]),
                  st.number_input("Oldpeak", 0.0, 10.0), st.selectbox("Slope (0-2)", [0,1,2]), st.selectbox("Major Vessels (0-3)", [0,1,2,3]),
                  st.selectbox("Thal (1-3)", [1,2,3])]
        path = "heart"
    else:
        inputs = [st.number_input("Age", 1, 100), st.selectbox("Gender (1=M, 0=F)", [1,0]), st.number_input("Total Bilirubin", 0.0, 10.0),
                  st.number_input("Direct Bilirubin", 0.0, 10.0), st.number_input("Alkaline Phosphotase", 10, 3000), st.number_input("Sgpt", 10, 2000),
                  st.number_input("Sgot", 10, 2000), st.number_input("Total Proteins", 0.0, 10.0), st.number_input("Albumin", 0.0, 10.0),
                  st.number_input("A/G Ratio", 0.0, 5.0)]
        path = "liver"
    
    submit = st.form_submit_button("Analyze Health Data")

if submit:
    try:
        res = requests.post("http://localhost:5000/predict", json={"type": path, "features": inputs})
        prob = res.json()['probability']
        st.write(f"### Risk Probability: {prob*100:.2f}%")
        
        fig, ax = plt.subplots()
        ax.bar(['Healthy', 'Risk'], [1-prob, prob], color=['#2ecc71', '#e74c3c'])
        st.pyplot(fig)
        
        if prob > 0.5:
            st.error("⚠️ ALERT: High risk detected. Please consult a specialist immediately.")
        else:
            st.success("✅ Good News: You appear healthy. Maintain your lifestyle!")
    except:
        st.error("Error: Is the Backend Flask API running?")
"""
}

# The fix is here: encoding="utf-8"
for file_path, content in files.items():
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)

print("✅ Project setup complete! All files generated correctly with UTF-8 encoding.")