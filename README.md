# Medical Insurance Cost Prediction

This project predicts medical insurance charges using a machine learning model trained on demographic and health data. It provides a REST API for predictions via Flask.

---

## Features

- **Model Training:** Trains a linear regression model on insurance data (`model_train.py`).
- **API:** Flask API for predicting insurance charges (`main.py`).
- **Testing:** Includes unit tests for API and logging.
- **Dockerized:** Ready to run in a Docker container.

---

## Project Structure

```
.
├── data/
│   └── insurance.csv         # Input dataset
├── models/
│   ├── model.pkl             # Trained model (generated)
│   └── scaler.pkl            # Scaler (generated)
├── logs/
│   └── api.log               # API logs (generated)
├── main.py                   # Flask API
├── model_train.py            # Model training script
├── requirements.txt          # Python dependencies
├── Dockerfile                # Docker configuration
├── tests/
│   ├── test_api.py           # API tests
│   └── test_logging.py       # Logging tests
└── README.md                 # Project documentation
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone <repo-url>
cd "Medical Insurance Cost Prediction"
```

### 2. Prepare the Data

Place your `insurance.csv` file in the `data/` directory.

### 3. Install Dependencies

```bash
python -m venv venv
venv\Scripts\activate  # On Windows
pip install -r requirements.txt
```

### 4. Train the Model

```bash
python model_train.py
```

This will generate `models/model.pkl` and `models/scaler.pkl`.

### 5. Run the API

```bash
python main.py
```

The API will be available at `http://localhost:5000/predict`.

---

## API Usage

**Endpoint:** `POST /predict`

**Request JSON Example:**
```json
{
  "age": 29,
  "bmi": 27.9,
  "children": 0,
  "sex_male": 1,
  "smoker_yes": 0,
  "region_northwest": 0,
  "region_southeast": 0,
  "region_southwest": 1
}
```

**Response Example:**
```json
{
  "predicted_charges": 3456.78
}
```

---

## Running with Docker

1. **Build the image:**
   ```bash
   docker build -t insurance-cost-prediction .
   ```

2. **Run the container:**
   ```bash
   docker run -it --rm -p 5000:5000 insurance-cost-prediction
   ```

---

## Testing

Run all tests using:

```bash
pytest
```

---

## License

This project is for educational