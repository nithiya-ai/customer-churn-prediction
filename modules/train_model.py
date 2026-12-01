
# ============================================================
# CUSTOMER CHURN PREDICTION
# TRAIN AND COMPARE FOUR MACHINE LEARNING ALGORITHMS
# ============================================================

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from data_preprocessing import preprocess_data


# ============================================================
# STEP 2: PROJECT DIRECTORY
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "telecom_churn.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# STEP 3: LOAD DATASET
# ============================================================

print("\nLoading Customer Churn Dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)


# ============================================================
# STEP 4: DATA PREPROCESSING
# ============================================================

print("\nPreprocessing Dataset...")

X, y = preprocess_data(df)

print("Preprocessing completed!")
print("Total Features:", X.shape[1])


# ============================================================
# STEP 5: TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# ============================================================
# STEP 6: DEFINE MACHINE LEARNING MODELS
# ============================================================

models = {

    # MODEL 1: LOGISTIC REGRESSION

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    # MODEL 2: DECISION TREE

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=42
    ),

    # MODEL 3: RANDOM FOREST

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    # MODEL 4: XGBOOST

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# ============================================================
# STEP 7: TRAIN AND EVALUATE MODELS
# ============================================================

results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    # Train model
    model.fit(X_train, y_train)

    # Predict customer churn
    y_pred = model.predict(X_test)

    # Get churn probability
    y_probability = model.predict_proba(X_test)[:, 1]

    # Calculate performance metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    # Store trained model
    trained_models[name] = model

    # Display evaluation
    print(f"\nAccuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")
    print(f"ROC-AUC:   {roc_auc * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )


# ============================================================
# STEP 8: COMPARE ALL MODELS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n" + "=" * 65)
print("MACHINE LEARNING MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))


# ============================================================
# STEP 9: SAVE COMPARISON RESULTS
# ============================================================

comparison_path = os.path.join(
    RESULT_DIR,
    "model_comparison.csv"
)

results_df.to_csv(
    comparison_path,
    index=False
)

print("\nModel comparison saved successfully!")
print("Location:", comparison_path)


# ============================================================
# STEP 10: SELECT BEST MODEL USING F1 SCORE
# ============================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_f1 = results_df.iloc[0]["F1 Score"]

print("\n" + "=" * 60)
print("BEST MODEL SELECTION")
print("=" * 60)

print("Best Model:", best_model_name)
print(f"Best F1 Score: {best_f1 * 100:.2f}%")


# ============================================================
# STEP 11: SAVE BEST MODEL
# ============================================================

joblib.dump(
    best_model,
    os.path.join(
        MODEL_DIR,
        "best_churn_model.pkl"
    )
)

joblib.dump(
    X.columns.tolist(),
    os.path.join(
        MODEL_DIR,
        "best_model_columns.pkl"
    )
)

print("\nBest model saved successfully!")

print("Model Path:", os.path.join(
    MODEL_DIR,
    "best_churn_model.pkl"
))

print("\nAll four models trained and evaluated successfully!")

# ============================================================
# END OF PROGRAM
# ============================================================