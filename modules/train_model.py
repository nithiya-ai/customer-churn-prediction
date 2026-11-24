
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Import preprocessing function
from data_preprocessing import preprocess_data

# Get project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset path
DATA_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "telecom_churn.csv"
)

# Model save directory
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
print("Loading customer churn dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

# Preprocess data
print("\nPreprocessing data...")

X, y = preprocess_data(df)

print("Data preprocessing completed!")
print("Features:", X.shape[1])

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Initialize Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

# Train model
print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Model Evaluation ---")

print(f"Model Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# Save trained model
joblib.dump(
    model,
    os.path.join(MODEL_DIR, "churn_model.pkl")
)

# Save feature columns
joblib.dump(
    X.columns.tolist(),
    os.path.join(MODEL_DIR, "model_columns.pkl")
)

print("\nModel trained and saved successfully!")
print("Saved inside:", MODEL_DIR)