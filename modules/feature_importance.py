
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "churn_model_optimized.pkl"
)

COLUMNS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "optimized_model_columns.pkl"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==========================================
# 2. CHECK MODEL FILES
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Optimized model not found. "
        "Run model_optimization.py first."
    )

if not os.path.exists(COLUMNS_PATH):
    raise FileNotFoundError(
        "Optimized model columns not found."
    )


# ==========================================
# 3. LOAD OPTIMIZED MODEL
# ==========================================

print("\nLoading optimized Random Forest model...")

model = joblib.load(MODEL_PATH)

feature_names = joblib.load(COLUMNS_PATH)

print("Model loaded successfully!")


# ==========================================
# 4. EXTRACT FEATURE IMPORTANCE
# ==========================================

print("\nCalculating feature importance...")

importance_values = model.feature_importances_

if len(feature_names) != len(importance_values):
    raise ValueError(
        "Feature names do not match model importance values."
    )

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort features from highest to lowest importance

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

importance_df["Importance_Percentage"] = (
    importance_df["Importance"] * 100
)


# ==========================================
# 5. DISPLAY TOP 15 FEATURES
# ==========================================

print("\nTOP 15 IMPORTANT FEATURES")

print(
    importance_df.head(15).to_string(
        index=False,
        formatters={
            "Importance": "{:.4f}".format,
            "Importance_Percentage": "{:.2f}%".format
        }
    )
)


# ==========================================
# 6. SAVE FEATURE IMPORTANCE CSV
# ==========================================

csv_path = os.path.join(
    RESULTS_DIR,
    "feature_importance.csv"
)

importance_df.to_csv(
    csv_path,
    index=False
)

print("\nFeature importance CSV saved:")
print(csv_path)


# ==========================================
# 7. CREATE FEATURE IMPORTANCE CHART
# ==========================================

top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    top_features["Feature"],
    top_features["Importance_Percentage"]
)

plt.xlabel("Importance (%)")

plt.ylabel("Customer Features")

plt.title(
    "Top 15 Customer Churn Feature Importance"
)

plt.tight_layout()


# ==========================================
# 8. SAVE FEATURE IMPORTANCE CHART
# ==========================================

chart_path = os.path.join(
    RESULTS_DIR,
    "feature_importance.png"
)

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFeature importance chart saved:")
print(chart_path)


# ==========================================
# 9. DISPLAY CHART
# ==========================================

plt.show()


# ==========================================
# 10. COMPLETION
# ==========================================

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")