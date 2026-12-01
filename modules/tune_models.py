
# ==========================================================
# CUSTOMER CHURN PREDICTION
# HYPERPARAMETER TUNING - FOUR ML ALGORITHMS
# ==========================================================

import os
import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

from data_loader import load_data
from data_preprocessing import preprocess_data


# ----------------------------------------------------------
# STEP 1: CREATE PROJECT PATHS
# ----------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "telecom_churn.csv"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ----------------------------------------------------------
# STEP 2: LOAD AND PREPROCESS DATA
# ----------------------------------------------------------

print("\nLoading customer churn dataset...")

df = load_data(DATA_PATH)

X, y = preprocess_data(df)

print("\nDataset loaded successfully.")
print("Original dataset shape:", df.shape)
print("Total records:", len(X))
print("Total features:", X.shape[1])


# Save feature names

if hasattr(X, "columns"):
    feature_columns = X.columns.tolist()
else:
    feature_columns = [
        f"feature_{i}" for i in range(X.shape[1])
    ]


# ----------------------------------------------------------
# STEP 3: SPLIT DATA
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ----------------------------------------------------------
# STEP 4: DEFINE ALGORITHMS AND PARAMETERS
# ----------------------------------------------------------

models = {

    "Logistic Regression": {

        "model": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=5000,
                random_state=42
            ))
        ]),

        "params": {
            "classifier__C": [0.01, 0.1, 1, 5, 10],
            "classifier__class_weight": [None, "balanced"],
            "classifier__solver": ["lbfgs"]
        }
    },

    "Decision Tree": {

        "model": DecisionTreeClassifier(
            random_state=42
        ),

        "params": {
            "max_depth": [3, 5, 7, 10, 15, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 5, 10],
            "class_weight": [None, "balanced"]
        }
    },

    "Random Forest": {

        "model": RandomForestClassifier(
            random_state=42,
            n_jobs=1
        ),

        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": [None, "balanced"]
        }
    },

    "XGBoost": {

        "model": XGBClassifier(
            random_state=42,
            eval_metric="logloss",
            n_jobs=1
        ),

        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0]
        }
    }
}


# ----------------------------------------------------------
# STEP 5: PERFORM HYPERPARAMETER TUNING
# ----------------------------------------------------------

cv_strategy = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

results = []

best_model = None
best_model_name = None
best_cv_score = -1

for model_name, config in models.items():

    print("\n" + "=" * 60)
    print("TUNING:", model_name)
    print("=" * 60)

    search = RandomizedSearchCV(
        estimator=config["model"],
        param_distributions=config["params"],
        n_iter=8,
        scoring="f1",
        cv=cv_strategy,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    tuned_model = search.best_estimator_

    print("\nBest parameters:")
    print(search.best_params_)

    print(
        "Best cross-validation F1:",
        round(search.best_score_, 4)
    )


    # ------------------------------------------------------
    # STEP 6: EVALUATE ON TEST DATA
    # ------------------------------------------------------

    y_pred = tuned_model.predict(X_test)
    y_prob = tuned_model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    print("\nTest Results:")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(roc_auc, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    results.append({
        "Model": model_name,
        "CV F1 Score": search.best_score_,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "Best Parameters": str(search.best_params_)
    })


    # Select best model using cross-validation F1

    if search.best_score_ > best_cv_score:

        best_cv_score = search.best_score_
        best_model = tuned_model
        best_model_name = model_name


# ----------------------------------------------------------
# STEP 7: SAVE COMPARISON RESULTS
# ----------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV F1 Score",
    ascending=False
)

comparison_path = os.path.join(
    RESULTS_DIR,
    "tuned_model_comparison.csv"
)

results_df.to_csv(
    comparison_path,
    index=False
)

print("\nTUNED MODEL COMPARISON")

print(results_df.to_string(index=False))


# ----------------------------------------------------------
# STEP 8: SAVE BEST TUNED MODEL
# ----------------------------------------------------------

model_path = os.path.join(
    MODEL_DIR,
    "tuned_best_churn_model.pkl"
)

columns_path = os.path.join(
    MODEL_DIR,
    "tuned_model_columns.pkl"
)

joblib.dump(best_model, model_path)

joblib.dump(
    feature_columns,
    columns_path
)


# ----------------------------------------------------------
# STEP 9: FINAL OUTPUT
# ----------------------------------------------------------

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING COMPLETED")
print("=" * 60)

print("Best model:", best_model_name)

print(
    "Best cross-validation F1:",
    round(best_cv_score, 4)
)

print("Model saved:", model_path)
print("Feature columns saved:", columns_path)
print("Comparison saved:", comparison_path)