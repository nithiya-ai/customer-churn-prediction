
import os
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from data_preprocessing import preprocess_data


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "telecom_churn.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading customer churn dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)


# ==========================================
# 3. DATA PREPROCESSING
# ==========================================

print("\nPreprocessing data...")

X, y = preprocess_data(df)

print("Features:", X.shape[1])


# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 5. BASELINE MODEL
# ==========================================

print("\nTraining baseline Random Forest...")

baseline_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)

baseline_probability = baseline_model.predict_proba(
    X_test
)[:, list(baseline_model.classes_).index(1)]


# ==========================================
# 6. BASELINE EVALUATION
# ==========================================

baseline_results = {
    "Accuracy": accuracy_score(
        y_test, baseline_predictions
    ),
    "Precision": precision_score(
        y_test, baseline_predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, baseline_predictions, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, baseline_predictions, zero_division=0
    ),
    "ROC AUC": roc_auc_score(
        y_test, baseline_probability
    )
}

print("\nBASELINE MODEL RESULTS")

for metric, value in baseline_results.items():
    print(f"{metric}: {value:.4f}")


# ==========================================
# 7. HYPERPARAMETER TUNING
# ==========================================

print("\nStarting RandomizedSearchCV...")

parameter_grid = {
    "n_estimators": [200, 300, 400, 500],
    "max_depth": [None, 10, 15, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.8],
    "class_weight": [
        "balanced",
        "balanced_subsample",
        None
    ]
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(
        random_state=42
    ),
    param_distributions=parameter_grid,
    n_iter=15,
    cv=5,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

random_search.fit(X_train, y_train)


# ==========================================
# 8. BEST MODEL
# ==========================================

optimized_model = random_search.best_estimator_

print("\nBest Parameters:")

print(random_search.best_params_)

print("\nBest Cross-Validation F1 Score:")

print(round(random_search.best_score_, 4))


# ==========================================
# 9. OPTIMIZED MODEL EVALUATION
# ==========================================

optimized_predictions = optimized_model.predict(X_test)

optimized_probability = optimized_model.predict_proba(
    X_test
)[:, list(optimized_model.classes_).index(1)]


optimized_results = {
    "Accuracy": accuracy_score(
        y_test, optimized_predictions
    ),
    "Precision": precision_score(
        y_test, optimized_predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, optimized_predictions, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, optimized_predictions, zero_division=0
    ),
    "ROC AUC": roc_auc_score(
        y_test, optimized_probability
    )
}


print("\nOPTIMIZED MODEL RESULTS")

for metric, value in optimized_results.items():
    print(f"{metric}: {value:.4f}")


# ==========================================
# 10. MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame({
    "Metric": list(baseline_results.keys()),
    "Baseline Model": list(baseline_results.values()),
    "Optimized Model": list(optimized_results.values())
})

print("\nMODEL PERFORMANCE COMPARISON")

print(comparison.to_string(index=False))


# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

print("\nOPTIMIZED MODEL CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        optimized_predictions,
        zero_division=0
    )
)


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

print("\nOPTIMIZED MODEL CONFUSION MATRIX")

print(
    confusion_matrix(
        y_test,
        optimized_predictions
    )
)


# ==========================================
# 13. SAVE OPTIMIZED MODEL
# ==========================================

optimized_model_path = os.path.join(
    MODEL_DIR,
    "churn_model_optimized.pkl"
)

optimized_columns_path = os.path.join(
    MODEL_DIR,
    "optimized_model_columns.pkl"
)

joblib.dump(
    optimized_model,
    optimized_model_path
)

joblib.dump(
    X.columns.tolist(),
    optimized_columns_path
)

print("\nOptimized model saved successfully!")

print("Model:", optimized_model_path)

print("Columns:", optimized_columns_path)

print("\nMODEL OPTIMIZATION COMPLETED!")