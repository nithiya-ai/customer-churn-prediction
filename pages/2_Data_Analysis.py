
import streamlit as st
import pandas as pd
import plotly.express as px

st.title("Customer Data Analysis")

# Load dataset
df = pd.read_csv("dataset/telecom_churn.csv")

# Churn Distribution
st.subheader("1. Customer Churn Distribution")

churn_count = df["Churn"].value_counts().reset_index()
churn_count.columns = ["Churn", "Customers"]

fig1 = px.pie(
    churn_count,
    names="Churn",
    values="Customers",
    title="Churned vs Retained Customers",
    hole=0.4
)

st.plotly_chart(fig1, use_container_width=True)

# Contract Analysis
st.subheader("2. Churn by Contract Type")

fig2 = px.histogram(
    df,
    x="Contract",
    color="Churn",
    barmode="group",
    title="Customer Churn by Contract Type"
)

st.plotly_chart(fig2, use_container_width=True)

# Monthly Charges
st.subheader("3. Monthly Charges Analysis")

fig3 = px.box(
    df,
    x="Churn",
    y="MonthlyCharges",
    color="Churn",
    title="Monthly Charges vs Customer Churn"
)

st.plotly_chart(fig3, use_container_width=True)

# Tenure Analysis
st.subheader("4. Customer Tenure Analysis")

fig4 = px.histogram(
    df,
    x="tenure",
    color="Churn",
    nbins=20,
    title="Customer Tenure vs Churn"
)

st.plotly_chart(fig4, use_container_width=True)

# Payment Method
st.subheader("5. Churn by Payment Method")

fig5 = px.histogram(
    df,
    x="PaymentMethod",
    color="Churn",
    barmode="group",
    title="Payment Method vs Churn"
)

st.plotly_chart(fig5, use_container_width=True)