from flask import Flask, request, jsonify
import numpy as np
import joblib
import logging
import os

# Set up logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/api.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s"
)

# Load model and scaler
model = joblib.load("./models/model.pkl")
scaler = joblib.load("./models/scaler.pkl")

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    try:
        features = [
            data['age'],
            data['bmi'],
            data['children'],
            data['sex_male'],
            data['smoker_yes'],
            data['region_northwest'],
            data['region_southeast'],
            data['region_southwest']
        ]
        X = np.array(features).reshape(1, -1)
        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
        result = round(prediction, 2)

        logging.info(f"Input: {data} → Prediction: {result}")
        return jsonify({'predicted_charges': result})
    except KeyError as e:
        logging.error(f"Missing key in input: {e}")
        return jsonify({'error': f'Missing key: {str(e)}'}), 400

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)