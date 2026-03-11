import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

print("--- Heart Model Training Started ---")

if not os.path.exists('models'):
    os.makedirs('models')

print("Loading Heart dataset...")
data = pd.DataFrame({
    'age': [52, 53, 70, 61, 62, 58, 55, 44, 51, 48, 45, 39, 60, 55, 50],
    'sex': [1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1],
    'cp': [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 2, 0, 0, 3],
    'trestbps': [125, 140, 145, 148, 138, 100, 130, 120, 110, 130, 130, 120, 140, 130, 150],
    'chol': [212, 203, 174, 203, 294, 248, 262, 263, 175, 256, 234, 200, 250, 240, 230],
    'fbs': [0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
    'restecg': [1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1],
    'thalach': [168, 155, 125, 161, 106, 122, 155, 173, 123, 150, 160, 140, 155, 150, 160],
    'exang': [0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
    'oldpeak': [1.0, 3.1, 2.6, 0.0, 1.9, 1.0, 0.0, 0.0, 0.6, 0.0, 1.2, 0.0, 1.5, 0.5, 2.0],
    'slope': [2, 0, 0, 2, 1, 1, 2, 2, 2, 2, 1, 1, 1, 2, 1],
    'ca': [2, 0, 0, 1, 3, 0, 0, 0, 0, 2, 0, 0, 1, 0, 0],
    'thal': [3, 3, 3, 3, 2, 2, 2, 3, 2, 2, 2, 2, 3, 2, 3],
    'target': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1]
})

print("Preprocessing and Training Heart Model...")
X = data.drop('target', axis=1)
y = data['target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

joblib.dump(model, 'models/heart_model.pkl')
joblib.dump(scaler, 'models/heart_scaler.pkl')

print("✅ SUCCESS: Heart model saved to models/heart_model.pkl")