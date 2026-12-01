
import streamlit as st
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

st.title("Machine Learning Model Training")

st.write("Train and evaluate customer churn prediction models.")

# Load dataset
df = pd.read_csv("dataset/telecom_churn.csv")

# Clean TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Separate features and target
X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# Numerical preprocessing
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# Train and test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

st.subheader("Dataset Split")
st.write("Training Records:", len(X_train))
st.write("Testing Records:", len(X_test))

# Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

# Train models when button is clicked
if st.button("Train Machine Learning Models"):

    results = []
    trained_models = {}

    progress = st.progress(0)

    for index, (name, model) in enumerate(models.items()):

        st.write(f"Training {name}...")

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, probabilities)
        })

        trained_models[name] = pipeline

        progress.progress((index + 1) / len(models))

    # Create results DataFrame
    results_df = pd.DataFrame(results)

    # Create models folder
    os.makedirs("models", exist_ok=True)

    # Save comparison results
    results_df.to_csv(
        "models/model_comparison.csv",
        index=False
    )

    st.success("Model comparison results saved successfully!")

    # Select best model using ROC-AUC
    best_index = results_df["ROC-AUC"].idxmax()
    best_model_name = results_df.loc[best_index, "Model"]
    best_model = trained_models[best_model_name]

    # Save best model
    joblib.dump(
        best_model,
        "models/best_churn_model.pkl"
    )

    st.success("Model training completed!")

    # Display comparison
    st.subheader("Model Performance Comparison")

    st.dataframe(
        results_df.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC-AUC": "{:.2%}"
        }),
        width="stretch"
    )

    # Display best model
    st.subheader("Best Performing Model")
    st.success(f"Best Model: {best_model_name}")

    # Confusion matrix
    st.subheader("Confusion Matrix")

    best_predictions = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_predictions)

    st.write(pd.DataFrame(
        cm,
        index=["Actual No Churn", "Actual Churn"],
        columns=["Predicted No Churn", "Predicted Churn"]
    ))

    # Classification report
    st.subheader("Classification Report")

    st.text(classification_report(
        y_test,
        best_predictions,
        target_names=["No Churn", "Churn"],
        zero_division=0
    ))

    st.info("Trained model saved in models/best_churn_model.pkl")