
import streamlit as st
import pandas as pd
import plotly.express as px
import os

# Page configuration
st.set_page_config(
    page_title="Model Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Performance Dashboard")

st.write(
    "Compare Logistic Regression and Random Forest "
    "Machine Learning models."
)

# Load model comparison results
file_path = "models/model_comparison.csv"

if not os.path.exists(file_path):
    st.warning(
        "Model results not found. "
        "Please open Model Training and train your models first."
    )
    st.stop()

df = pd.read_csv(file_path)

# Check required columns
required_columns = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

if not all(col in df.columns for col in required_columns):
    st.error("Model comparison file has an incorrect format.")
    st.stop()

# Model comparison table
st.subheader("1. Model Performance Comparison")

st.dataframe(
    df.style.format({
        "Accuracy": "{:.2%}",
        "Precision": "{:.2%}",
        "Recall": "{:.2%}",
        "F1 Score": "{:.2%}",
        "ROC-AUC": "{:.2%}"
    }),
    width="stretch"
)

# Select metric
st.subheader("2. Performance Analysis")

metric = st.selectbox(
    "Choose a performance metric",
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]
)

# Model comparison chart
fig = px.bar(
    df,
    x="Model",
    y=metric,
    color="Model",
    text=metric,
    title=f"Model Comparison - {metric}"
)

fig.update_traces(
    texttemplate="%{text:.2%}",
    textposition="outside"
)

fig.update_layout(
    yaxis_title=metric,
    xaxis_title="Machine Learning Model",
    yaxis_range=[0, 1.1]
)

st.plotly_chart(fig, width="stretch")

# Best performing model
st.subheader("3. Best Performing Model")

best_model = df.loc[df["ROC-AUC"].idxmax()]

col1, col2 = st.columns(2)

col1.metric(
    "Best Model",
    best_model["Model"]
)

col2.metric(
    "Best ROC-AUC",
    f"{best_model['ROC-AUC']:.2%}"
)

st.success(
    f"{best_model['Model']} has the highest ROC-AUC score."
)

# Detailed comparison
st.subheader("4. All Model Metrics")

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

for metric_name in metrics:

    fig = px.bar(
        df,
        x="Model",
        y=metric_name,
        color="Model",
        title=f"{metric_name} Comparison"
    )

    fig.update_layout(
        yaxis_title=metric_name,
        yaxis_range=[0, 1]
    )

    st.plotly_chart(fig, width="stretch")

st.success("Model Performance Dashboard Loaded Successfully!")