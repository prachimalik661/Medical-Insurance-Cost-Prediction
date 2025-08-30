import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/insurance.csv")

# One-hot encode categorical variables
df = pd.get_dummies(df, columns=["sex", "smoker", "region"], drop_first=True)

# Features and target
X = df.drop("charges", axis=1)
y = df["charges"]

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Baseline model
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
baseline_preds = baseline.predict(X_test)

# Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Save model and scaler
os.makedirs("./models", exist_ok=True)
joblib.dump(model, "./models/model.pkl")
joblib.dump(scaler, "./models/scaler.pkl")

# Metrics
print("Baseline R²:", r2_score(y_test, baseline_preds))
print("Model R²:", r2_score(y_test, y_pred))

# Plot actual vs predicted for both
plt.figure(figsize=(10,5))

# Linear Regression
sns.scatterplot(x=y_test, y=y_pred, label="Linear Regression", alpha=0.6)

# Baseline
sns.scatterplot(x=y_test, y=baseline_preds, label="Baseline", alpha=0.6)

plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)  # Ideal line
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted: Linear vs Baseline")
plt.legend()
plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()