

# ==========================================================
# CUSTOMER CHURN PREDICTION
# TUNED MODEL EVALUATION AND VISUALIZATION
# ==========================================================

import os
import ast
import pandas as pd
import matplotlib

# Use non-interactive backend to prevent chart display from
# blocking script execution
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

from data_loader import load_data
from data_preprocessing import preprocess_data


# ----------------------------------------------------------
# STEP 1: PROJECT PATHS
# ----------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "telecom_churn.csv"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(BASE_DIR, "models")

COMPARISON_PATH = os.path.join(
    RESULTS_DIR, "tuned_model_comparison.csv"
)

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ----------------------------------------------------------
# STEP 2: LOAD DATA
# ----------------------------------------------------------

print("\nLoading customer churn dataset...", flush=True)

df = load_data(DATA_PATH)

X, y = preprocess_data(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Dataset loaded successfully.", flush=True)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ----------------------------------------------------------
# STEP 3: LOAD TUNED MODEL PARAMETERS
# ----------------------------------------------------------

print("\nLoading tuned model parameters...", flush=True)

comparison_df = pd.read_csv(COMPARISON_PATH)

print("Tuned model parameters loaded.", flush=True)


# ----------------------------------------------------------
# STEP 4: CREATE MODEL DEFINITIONS
# ----------------------------------------------------------

model_definitions = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=5000,
            random_state=42
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ),

    "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        n_jobs=1
    )
}


# ----------------------------------------------------------
# STEP 5: TRAIN MODELS WITH BEST PARAMETERS
# ----------------------------------------------------------

trained_models = {}

for _, row in comparison_df.iterrows():

    model_name = row["Model"]

    print("\nTraining:", model_name, flush=True)

    best_params = ast.literal_eval(
        row["Best Parameters"]
    )

    model = model_definitions[model_name]

    model.set_params(**best_params)

    model.fit(X_train, y_train)

    trained_models[model_name] = model

    print("Training completed:", model_name, flush=True)


# ----------------------------------------------------------
# STEP 6: CONFUSION MATRIX - RANDOM FOREST
# ----------------------------------------------------------

print(
    "\nGenerating Random Forest Confusion Matrix...",
    flush=True
)

rf_model = trained_models["Random Forest"]

rf_predictions = rf_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    rf_predictions,
    labels=[0, 1]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

fig, ax = plt.subplots(figsize=(8, 6))

disp.plot(
    ax=ax,
    values_format="d"
)

ax.set_title("Tuned Random Forest - Confusion Matrix")

fig.tight_layout()

confusion_path = os.path.join(
    RESULTS_DIR,
    "tuned_random_forest_confusion_matrix.png"
)

fig.savefig(
    confusion_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Confusion Matrix saved:",
    confusion_path,
    flush=True
)


# ----------------------------------------------------------
# STEP 7: ROC CURVE - ALL FOUR MODELS
# ----------------------------------------------------------

print("\nGenerating ROC Curve...", flush=True)

fig, ax = plt.subplots(figsize=(10, 7))

for model_name, model in trained_models.items():

    print("Calculating ROC for:", model_name, flush=True)

    probabilities = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc_score = roc_auc_score(
        y_test,
        probabilities
    )

    ax.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc_score:.3f})"
    )

# Random classifier reference line
ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.set_title("ROC Curve - Tuned ML Algorithms")

ax.legend(loc="lower right")
ax.grid(True)

fig.tight_layout()

roc_path = os.path.join(
    RESULTS_DIR,
    "tuned_models_roc_curve.png"
)

fig.savefig(
    roc_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("ROC Curve saved:", roc_path, flush=True)


# ----------------------------------------------------------
# STEP 8: SAVE TUNED RANDOM FOREST
# ----------------------------------------------------------

best_model_path = os.path.join(
    MODEL_DIR,
    "tuned_best_churn_model.pkl"
)

joblib.dump(rf_model, best_model_path)

print(
    "\nTuned Random Forest saved successfully.",
    flush=True
)


# ----------------------------------------------------------
# STEP 9: FINAL OUTPUT
# ----------------------------------------------------------

print("\n" + "=" * 60)
print("MODEL EVALUATION COMPLETED")
print("=" * 60)

print("Confusion Matrix:", confusion_path)
print("ROC Curve:", roc_path)
print("Best model: Random Forest")

print("\nAll visualizations generated successfully!")