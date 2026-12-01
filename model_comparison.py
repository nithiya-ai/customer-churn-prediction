
import streamlit as st
import pandas as pd
import os

import plotly.express as px


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Model Comparison",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Machine Learning Model Comparison")

st.write(
    "Compare the performance of four machine learning "
    "algorithms used for customer churn prediction."
)


# =====================================================
# LOAD PROJECT PATH
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULT_PATH = os.path.join(
    BASE_DIR,
    "results",
    "model_comparison.csv"
)


# =====================================================
# LOAD COMPARISON DATA
# =====================================================

if not os.path.exists(RESULT_PATH):

    st.error("Model comparison file not found.")

    st.info(
        "Run this command first: "
        "python modules/train_model.py"
    )

    st.stop()


df = pd.read_csv(RESULT_PATH)


# =====================================================
# DISPLAY MODEL RESULTS
# =====================================================

st.subheader("Model Performance Summary")

st.dataframe(
    df.style.format({
        "Accuracy": "{:.2%}",
        "Precision": "{:.2%}",
        "Recall": "{:.2%}",
        "F1 Score": "{:.2%}",
        "ROC-AUC": "{:.2%}"
    }),
    use_container_width=True,
    hide_index=True
)


# =====================================================
# BEST MODEL
# =====================================================

best_model = df.loc[df["F1 Score"].idxmax()]

st.subheader("🏆 Best Performing Model")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Best Model",
    best_model["Model"]
)

col2.metric(
    "F1 Score",
    f'{best_model["F1 Score"]:.2%}'
)

col3.metric(
    "Accuracy",
    f'{best_model["Accuracy"]:.2%}'
)


# =====================================================
# ACCURACY COMPARISON
# =====================================================

st.subheader("1. Accuracy Comparison")

fig_accuracy = px.bar(
    df,
    x="Model",
    y="Accuracy",
    color="Model",
    text=df["Accuracy"].map(lambda x: f"{x:.2%}"),
    title="Accuracy of Different ML Algorithms"
)

fig_accuracy.update_layout(
    yaxis_tickformat=".0%",
    showlegend=False
)

st.plotly_chart(
    fig_accuracy,
    use_container_width=True
)


# =====================================================
# PRECISION, RECALL AND F1 SCORE
# =====================================================

st.subheader("2. Precision, Recall and F1 Score")

performance_df = df.melt(
    id_vars="Model",
    value_vars=["Precision", "Recall", "F1 Score"],
    var_name="Metric",
    value_name="Score"
)

fig_performance = px.bar(
    performance_df,
    x="Model",
    y="Score",
    color="Metric",
    barmode="group",
    title="Model Performance Metrics"
)

fig_performance.update_layout(
    yaxis_tickformat=".0%"
)

st.plotly_chart(
    fig_performance,
    use_container_width=True
)


# =====================================================
# ROC-AUC COMPARISON
# =====================================================

st.subheader("3. ROC-AUC Comparison")

fig_roc = px.bar(
    df,
    x="Model",
    y="ROC-AUC",
    color="Model",
    text=df["ROC-AUC"].map(lambda x: f"{x:.2%}"),
    title="ROC-AUC Score Comparison"
)

fig_roc.update_layout(
    yaxis_tickformat=".0%",
    showlegend=False
)

st.plotly_chart(
    fig_roc,
    use_container_width=True
)


# =====================================================
# DOWNLOAD REPORT
# =====================================================

st.subheader("4. Download Model Comparison Report")

csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Comparison Report",
    data=csv_data,
    file_name="model_comparison_report.csv",
    mime="text/csv"
)


st.success(
    "Model comparison dashboard loaded successfully!"
)
