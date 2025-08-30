import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main import app

def test_predict_route():
    client = app.test_client()
    payload = {
        "age": 29,
        "bmi": 27.9,
        "children": 0,
        "sex_male": 1,
        "smoker_yes": 0,
        "region_northwest": 0,
        "region_southeast": 0,
        "region_southwest": 1
    }
    res = client.post('/predict', json=payload)
    assert res.status_code == 200
    assert 'predicted_charges' in res.json
