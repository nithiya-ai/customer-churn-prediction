
import streamlit as st
import pandas as pd

st.title("Customer Data Overview")

# Load dataset
df = pd.read_csv("dataset/telecom_churn.csv")

# Calculate metrics
total_customers = len(df)
churned = (df["Churn"] == "Yes").sum()
retained = (df["Churn"] == "No").sum()
churn_rate = (churned / total_customers) * 100

# Display metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", total_customers)
col2.metric("Churned Customers", churned)
col3.metric("Retained Customers", retained)
col4.metric("Churn Rate", f"{churn_rate:.2f}%")

# Dataset preview
st.subheader("Customer Dataset")
st.dataframe(df.head(20))

# Churn distribution
st.subheader("Churn Distribution")
st.bar_chart(df["Churn"].value_counts())

# Dataset information
st.subheader("Dataset Information")
st.write("Total Rows:", df.shape[0])
st.write("Total Columns:", df.shape[1])