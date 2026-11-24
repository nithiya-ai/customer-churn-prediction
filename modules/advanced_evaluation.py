
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from data_preprocessing import preprocess_data


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "telecom_churn.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "churn_model_optimized.pkl"
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "results"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASET AND MODEL
# ==========================================

print("\nLoading dataset and optimized model...")

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

print("Dataset loaded:", df.shape)
print("Optimized model loaded successfully!")


# ==========================================
# 3. PREPROCESS DATA
# ==========================================

X, y = preprocess_data(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTest records:", len(X_test))


# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

churn_index = list(model.classes_).index(1)

y_probability = model.predict_proba(
    X_test
)[:, churn_index]


# ==========================================
# 5. PERFORMANCE METRICS
# ==========================================

results = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "ROC AUC": roc_auc_score(
        y_test, y_probability
    )
}

print("\nADVANCED MODEL EVALUATION")

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")


# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Stay", "Churn"],
        zero_division=0
    )
)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

print("\nCONFUSION MATRIX")

cm = confusion_matrix(y_test, y_pred)

print(cm)

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Stay", "Churn"]
).plot(
    ax=ax,
    cmap="Blues"
)

plt.title("Optimized Model Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "advanced_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()


# ==========================================
# 8. ROC CURVE
# ==========================================

fig, ax = plt.subplots(figsize=(7, 5))

RocCurveDisplay.from_predictions(
    y_test,
    y_probability,
    ax=ax
)

plt.title("Optimized Model ROC Curve")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "roc_curve.png"
    ),
    dpi=300
)

plt.close()


# ==========================================
# 9. PRECISION-RECALL CURVE
# ==========================================

fig, ax = plt.subplots(figsize=(7, 5))

PrecisionRecallDisplay.from_predictions(
    y_test,
    y_probability,
    ax=ax
)

plt.title("Optimized Model Precision-Recall Curve")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "precision_recall_curve.png"
    ),
    dpi=300
)

plt.close()


# ==========================================
# 10. SAVE METRICS
# ==========================================

metrics_df = pd.DataFrame(
    list(results.items()),
    columns=["Metric", "Score"]
)

metrics_path = os.path.join(
    RESULTS_DIR,
    "advanced_model_evaluation.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

print("\nEvaluation files saved successfully!")

print("Results folder:", RESULTS_DIR)

print("\nADVANCED MODEL EVALUATION COMPLETED!")