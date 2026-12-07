import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# ==========================================
# 1. SIMULATE & PREPROCESS CHURN DATASET
# ==========================================
def generate_synthetic_churn_data(n_samples=1000):
    np.random.seed(42)
    tenure = np.random.randint(1, 72, size=n_samples)
    monthly_charges = np.random.uniform(20.0, 120.0, size=n_samples)
    total_charges = tenure * monthly_charges * np.random.uniform(0.9, 1.1, size=n_samples)
    contract_type = np.random.choice([0, 1, 2], size=n_samples) # 0: Month-to-month, 1: One year, 2: Two year
    support_calls = np.random.randint(0, 6, size=n_samples)

    # Churn probability logic
    churn_prob = 1 / (1 + np.exp(-(-2.0 + (0.05 * monthly_charges) - (0.04 * tenure) + (0.5 * support_calls) - (0.8 * contract_type))))
    churn = (np.random.rand(n_samples) < churn_prob).astype(int)

    df = pd.DataFrame({
        'tenure': tenure,
        'monthly_charges': monthly_charges,
        'total_charges': total_charges,
        'contract_type': contract_type,
        'support_calls': support_calls,
        'churn': churn
    })
    return df

print("[INFO] Generating dataset and engineering features...")
df = generate_synthetic_churn_data()

# Feature Engineering (At least 3 new features)
df['avg_monthly_spend'] = df['total_charges'] / (df['tenure'] + 1)
df['tenure_group'] = pd.cut(df['tenure'], bins=[-1, 12, 36, 72], labels=[0, 1, 2]).astype(int)
df['support_to_tenure_ratio'] = df['support_calls'] / (df['tenure'] + 1)

features = ['tenure', 'monthly_charges', 'total_charges', 'contract_type', 'support_calls', 'avg_monthly_spend', 'tenure_group', 'support_to_tenure_ratio']
X = df[features].values
y = df['churn'].values

# Standard Scaling (Manual using NumPy)
X_mean = X.mean(axis=0)
X_std = X.std(axis=0) + 1e-8
X_scaled = (X - X_mean) / X_std

# Train-Test Split (80-20)
np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))
train_idx, test_idx = indices[:split], indices[split:]

X_train, y_train = X_scaled[train_idx], y[train_idx]
X_test, y_test = X_scaled[test_idx], y[test_idx]

# ==========================================
# 2. PURE NUMPY LOGISTIC REGRESSION TRAINING
# ==========================================
class PureNumPyLogisticRegression:
    def __init__(self, lr=0.1, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.epochs):
            model_output = self.sigmoid(np.dot(X, self.weights) + self.bias)
            dw = (1 / n_samples) * np.dot(X.T, (model_output - y))
            db = (1 / n_samples) * np.sum(model_output - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict_proba(self, X):
        return self.sigmoid(np.dot(X, self.weights) + self.bias)

model = PureNumPyLogisticRegression(lr=0.1, epochs=500)
model.fit(X_train, y_train)

# Model Evaluation
test_probs = model.predict_proba(X_test)
preds = (test_probs >= 0.5).astype(int)
accuracy = np.mean(preds == y_test)
print(f"[INFO] Model trained successfully using pure NumPy! Test Accuracy: {accuracy:.4f}")

# ==========================================
# 3. FASTAPI REST SERVICE SETUP
# ==========================================
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production-ready machine learning REST API built with pure NumPy & FastAPI.",
    version="1.0.0"
)

class CustomerData(BaseModel):
    tenure: int
    monthly_charges: float
    total_charges: float
    contract_type: int
    support_calls: int

@app.get("/")
def home():
    return {"status": "Online", "model": "Pure NumPy Logistic Regression", "accuracy": round(float(accuracy), 4)}

@app.post("/predict")
def predict_churn(data: CustomerData):
    # Feature engineering for incoming request
    avg_monthly_spend = data.total_charges / (data.tenure + 1)
    tenure_group = 0 if data.tenure <= 12 else (1 if data.tenure <= 36 else 2)
    support_to_tenure_ratio = data.support_calls / (data.tenure + 1)

    input_vector = np.array([[
        data.tenure,
        data.monthly_charges,
        data.total_charges,
        data.contract_type,
        data.support_calls,
        avg_monthly_spend,
        tenure_group,
        support_to_tenure_ratio
    ]])

    # Scale using training mean and std
    input_scaled = (input_vector - X_mean) / X_std
    prob = float(model.predict_proba(input_scaled)[0])
    prediction = int(prob >= 0.5)

    return {
        "churn_probability": round(prob, 4),
        "churn_prediction": prediction,
        "risk_level": "High" if prob >= 0.7 else "Moderate" if prob >= 0.4 else "Low",
        "actionable_insight": "Offer proactive retention discount" if prediction == 1 else "Customer is stable"
    }