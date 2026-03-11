from flask import Flask, request, jsonify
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
