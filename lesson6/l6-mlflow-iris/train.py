from pathlib import Path

import joblib
import pandas as pd
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("iris-logreg")

print("Tracking URI:", mlflow.get_tracking_uri())

# Load the Iris dataset
X, y = datasets.load_iris(return_X_y=True)

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define the model hyperparameters
params = {
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": 8888,
}

with mlflow.start_run():
    # ---- logs parameters ----
    for name, value in params.items():
        mlflow.log_param(name, value)


# Train the model
lr = LogisticRegression(**params)
print("Training the model...")
lr.fit(X_train, y_train)
print("Model trained")

# Predict on the test set
y_pred = lr.predict(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

mlflow.log_metric("accuracy", accuracy)

model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)
model_path = model_dir / "logistic_regression.joblib"
joblib.dump(lr, model_path)
print(f"Model saved to {model_path.resolve()}")

mlflow.sklearn.log_model(
    sk_model=lr,
    artifact_path="model",
    registered_model_name="iris_logreg_model",
)