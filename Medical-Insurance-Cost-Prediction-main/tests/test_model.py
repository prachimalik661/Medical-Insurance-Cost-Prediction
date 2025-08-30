import joblib
import numpy as np
import os

def test_model_prediction():
    model = joblib.load("models/model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    test_input = np.array([[29, 27.9, 0, 1, 0, 0, 0, 1]])
    scaled = scaler.transform(test_input)
    prediction = model.predict(scaled)

    assert prediction.shape == (1,)
    assert prediction[0] > 0  # medical charges should be positive
