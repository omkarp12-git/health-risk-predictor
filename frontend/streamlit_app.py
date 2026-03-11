import streamlit as st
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
