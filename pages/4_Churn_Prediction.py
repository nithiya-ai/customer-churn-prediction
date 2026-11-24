
import streamlit as st
import pandas as pd
import joblib
import os

st.title("Customer Churn Prediction")

st.write(
    "Enter customer details below to predict "
    "the probability of customer churn."
)

# Load trained model
model_path = "models/best_churn_model.pkl"

if not os.path.exists(model_path):
    st.error("Trained model not found. Please train the model first.")
    st.stop()

model = joblib.load(model_path)

# Customer input form
st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox(
        "Gender", ["Female", "Male"]
    )

    senior = st.selectbox(
        "Senior Citizen", [0, 1]
    )

    partner = st.selectbox(
        "Partner", ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents", ["Yes", "No"]
    )

    tenure = st.number_input(
        "Tenure (Months)", 0, 72, 12
    )

    phone = st.selectbox(
        "Phone Service", ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

with col2:
    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value=70.0
    )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0
    )


# Predict button

# Predict button

# Predict button
if st.button("Predict Customer Churn"):

    # Create customer DataFrame
    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    # Generate prediction
    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    # Customer risk category
    st.subheader("Customer Risk Analysis")

    if probability < 0.30:
        risk_category = "Low Risk"
        st.success("LOW RISK - Customer is likely to stay.")

    elif probability < 0.60:
        risk_category = "Medium Risk"
        st.warning("MEDIUM RISK - Customer needs attention.")

    else:
        risk_category = "High Risk"
        st.error("HIGH RISK - Customer may leave.")

    st.write("Risk Category:", risk_category)

    st.progress(float(probability))

    # Retention recommendations
    st.subheader("Retention Recommendations")

    recommendations = []

    if contract == "Month-to-month":
        recommendations.append(
            "Offer a long-term contract with attractive benefits."
        )

    if tenure < 12:
        recommendations.append(
            "Provide additional onboarding and customer support."
        )

    if monthly > 80:
        recommendations.append(
            "Review monthly charges and offer a suitable pricing plan."
        )

    if tech_support == "No":
        recommendations.append(
            "Offer technical support assistance."
        )

    if online_security == "No":
        recommendations.append(
            "Introduce an online security package."
        )

    if not recommendations:
        recommendations.append(
            "Offer loyalty benefits and maintain regular engagement."
        )

    for recommendation in recommendations:
        st.info("💡 " + recommendation)
