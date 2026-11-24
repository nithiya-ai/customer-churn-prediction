
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import joblib

from modules.data_loader import load_data


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction System")

st.caption(
    "Machine Learning Powered Customer Retention Analytics"
)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "telecom_churn.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "churn_model_optimized.pkl"
)

COLUMNS_PATH = os.path.join(
    BASE_DIR, "models", "optimized_model_columns.pkl"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")


# ==========================================
# 3. LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

df = load_data(DATA_PATH)


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Data Exploration",
        "Model Training",
        "Model Evaluation",
        "Feature Importance",
        "Churn Prediction"
    ]
)


# ==========================================
# 5. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("Business Overview")

    total_customers = len(df)

    churned = (df["Churn"] == "Yes").sum()

    active = (df["Churn"] == "No").sum()

    churn_rate = (churned / total_customers) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Churn Rate", f"{churn_rate:.2f}%")
    col4.metric("Active Customers", f"{active:,}")

    st.divider()

    st.subheader("Customer Distribution")

    churn_data = pd.DataFrame({
        "Customer Status": ["Churned", "Active"],
        "Customers": [churned, active]
    })

    fig = px.pie(
        churn_data,
        names="Customer Status",
        values="Customers",
        hole=0.5,
        title="Customer Retention Overview"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Churn by Contract Type")

    contract_data = (
        df.groupby(["Contract", "Churn"])
        .size()
        .reset_index(name="Customers")
    )

    fig2 = px.bar(
        contract_data,
        x="Contract",
        y="Customers",
        color="Churn",
        barmode="group",
        title="Customer Churn Across Contract Types"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.success("Dataset successfully loaded!")


# ==========================================
# 6. DATA EXPLORATION
# ==========================================

elif page == "Data Exploration":

    st.header("Data Exploration")

    st.subheader("Customer Records")

    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)

    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])

    st.subheader("Missing Values")

    missing_data = df.isnull().sum().reset_index()

    missing_data.columns = [
        "Column", "Missing Values"
    ]

    st.dataframe(missing_data, use_container_width=True)

    st.subheader("Churn Distribution")

    st.write(df["Churn"].value_counts())

    st.subheader("Duplicate Records")

    st.write(
        f"Total duplicate records: {df.duplicated().sum()}"
    )


# ==========================================
# 7. MODEL TRAINING
# ==========================================

elif page == "Model Training":

    st.header("Model Training")

    st.write(
        "Optimized Random Forest Machine Learning Model"
    )

    if (
        os.path.exists(MODEL_PATH)
        and os.path.exists(COLUMNS_PATH)
    ):

        st.success(
            "Optimized Random Forest model is available!"
        )

        st.info(
            "The optimized model was trained using "
            "5,634 customer records."
        )

        st.success(
            "Optimized model feature columns are available."
        )

    else:

        st.warning(
            "Optimized model files not found. "
            "Run python modules/model_optimization.py "
            "to generate them."
        )


# ==========================================
# 8. MODEL EVALUATION
# ==========================================

elif page == "Model Evaluation":

    st.header("Model Evaluation")

    if (
        os.path.exists(MODEL_PATH)
        and os.path.exists(COLUMNS_PATH)
    ):

        st.success(
            "Optimized Random Forest model is available."
        )

        st.subheader("Optimized Model Performance")

        st.caption(
            "Metrics from your 1,409-record held-out test set."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Accuracy", "75.94%")
        col2.metric("Churn Recall", "78.34%")
        col3.metric("ROC-AUC", "84.29%")

        col4, col5 = st.columns(2)

        col4.metric("Churn Precision", "53.18%")
        col5.metric("Churn F1-score", "63.35%")

        st.divider()

        st.subheader("Baseline vs Optimized Model")

        comparison_data = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "ROC-AUC"
            ],
            "Baseline Model": [
                77.64, 56.84, 65.51, 60.87, 82.81
            ],
            "Optimized Model": [
                75.94, 53.18, 78.34, 63.35, 84.29
            ]
        })

        st.dataframe(
            comparison_data,
            use_container_width=True
        )

        fig = px.bar(
            comparison_data,
            x="Metric",
            y=["Baseline Model", "Optimized Model"],
            barmode="group",
            title="Baseline vs Optimized Model Performance",
            labels={
                "value": "Score (%)",
                "variable": "Model"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("Optimized Model Confusion Matrix")

        confusion_data = pd.DataFrame(
            [[777, 258], [81, 293]],
            index=["Actual Stay", "Actual Churn"],
            columns=["Predicted Stay", "Predicted Churn"]
        )

        st.dataframe(
            confusion_data,
            use_container_width=True
        )

        st.info(
            "The optimized model identifies 293 out of "
            "374 actual churn customers."
        )

        st.divider()

        # Advanced evaluation charts

        st.header("Advanced Evaluation Charts")

        evaluation_images = [
            (
                "advanced_confusion_matrix.png",
                "Confusion Matrix",
                "Shows correct and incorrect customer churn predictions."
            ),
            (
                "roc_curve.png",
                "ROC Curve",
                "Shows the model's ability to distinguish churn and non-churn customers."
            ),
            (
                "precision_recall_curve.png",
                "Precision-Recall Curve",
                "Shows the relationship between precision and recall."
            )
        ]

        for image_name, title, description in evaluation_images:

            image_path = os.path.join(
                RESULTS_DIR,
                image_name
            )

            st.subheader(title)
            st.caption(description)

            if os.path.exists(image_path):

                st.image(
                    image_path,
                    use_container_width=True
                )

            else:

                st.warning(
                    f"{image_name} not found. "
                    "Run python modules/advanced_evaluation.py first."
                )

        st.caption(
            "These are saved results from your previous "
            "optimization and evaluation runs, not a new evaluation."
        )

    else:

        st.warning(
            "Optimized model files not found. "
            "Please run model optimization first."
        )


# ==========================================
# 9. FEATURE IMPORTANCE
# ==========================================

elif page == "Feature Importance":

    st.header("Feature Importance Analysis")

    feature_path = os.path.join(
        RESULTS_DIR,
        "feature_importance.csv"
    )

    if os.path.exists(feature_path):

        importance_df = pd.read_csv(feature_path)

        if (
            "Feature" in importance_df.columns
            and "Importance_Percentage" in importance_df.columns
        ):

            top_features = (
                importance_df
                .sort_values(
                    "Importance_Percentage",
                    ascending=False
                )
                .head(15)
            )

            st.subheader("Top 15 Important Features")

            fig = px.bar(
                top_features.sort_values(
                    "Importance_Percentage"
                ),
                x="Importance_Percentage",
                y="Feature",
                orientation="h",
                title="Customer Churn Feature Importance",
                labels={
                    "Importance_Percentage": "Importance (%)",
                    "Feature": "Customer Feature"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Feature Importance Records")

            st.dataframe(
                top_features,
                use_container_width=True
            )

            st.download_button(
                "Download Feature Importance CSV",
                data=importance_df.to_csv(index=False),
                file_name="feature_importance.csv",
                mime="text/csv"
            )

        else:

            st.error(
                "The feature importance CSV does not contain "
                "the expected Feature and Importance_Percentage columns."
            )

    else:

        st.warning(
            "Feature importance file not found. "
            "Run python modules/feature_importance.py first."
        )


# ==========================================
# 10. CUSTOMER CHURN PREDICTION
# ==========================================

elif page == "Churn Prediction":

    st.header("Customer Churn Prediction")

    st.write(
        "Enter customer details to estimate "
        "the probability of customer churn."
    )

    if not os.path.exists(MODEL_PATH):

        st.error(
            "Optimized model not found. "
            "Please run model optimization first."
        )

        st.stop()

    if not os.path.exists(COLUMNS_PATH):

        st.error(
            "Optimized model feature columns not found."
        )

        st.stop()

    model = joblib.load(MODEL_PATH)

    model_columns = joblib.load(COLUMNS_PATH)

    # CUSTOMER INFORMATION FORM

    with st.form("customer_prediction_form"):

        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            partner = st.selectbox(
                "Has Partner",
                ["Yes", "No"]
            )

        with col2:

            dependents = st.selectbox(
                "Has Dependents",
                ["Yes", "No"]
            )

            tenure = st.slider(
                "Tenure (Months)",
                0, 72, 12
            )

        st.divider()

        st.subheader("Services Information")

        col1, col2 = st.columns(2)

        with col1:

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet_service = st.selectbox(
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

        with col2:

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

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

        st.divider()

        st.subheader("Billing Information")

        col1, col2 = st.columns(2)

        with col1:

            contract = st.selectbox(
                "Contract Type",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        with col2:

            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=2000.0,
                value=70.0
            )

            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=100000.0,
                value=840.0
            )

        submit = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    # MAKE CUSTOMER PREDICTION

    if submit:

        customer_data = pd.DataFrame([{

            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges

        }])

        try:

            training_features = df.drop(
                columns=["customerID", "Churn"]
            ).copy()

            training_features["TotalCharges"] = pd.to_numeric(
                training_features["TotalCharges"],
                errors="coerce"
            )

            median_total_charges = (
                training_features["TotalCharges"].median()
            )

            training_features["TotalCharges"] = (
                training_features["TotalCharges"].fillna(
                    median_total_charges
                )
            )

            customer_data["TotalCharges"] = pd.to_numeric(
                customer_data["TotalCharges"],
                errors="coerce"
            )

            customer_data["TotalCharges"] = (
                customer_data["TotalCharges"].fillna(
                    median_total_charges
                )
            )

            # Validate customer input values

            numeric_columns = [
                "SeniorCitizen",
                "tenure",
                "MonthlyCharges",
                "TotalCharges"
            ]

            for col in customer_data.columns:

                if col not in numeric_columns:

                    if customer_data[col].iloc[0] not in (
                        training_features[col].unique()
                    ):

                        raise ValueError(
                            f"Invalid value for {col}: "
                            f"{customer_data[col].iloc[0]}"
                        )

            # Combine training data and new customer

            combined_data = pd.concat(
                [
                    training_features,
                    customer_data
                ],
                ignore_index=True
            )

            # Encode categorical features consistently

            combined_encoded = pd.get_dummies(
                combined_data,
                drop_first=True,
                dtype=int
            )

            customer_encoded = combined_encoded.iloc[
                [-1]
            ].reindex(
                columns=model_columns,
                fill_value=0
            )

            if list(customer_encoded.columns) != list(model_columns):

                raise ValueError(
                    "Feature columns do not match the trained model."
                )

            # Prediction

            prediction = model.predict(
                customer_encoded
            )[0]

            churn_class_index = list(
                model.classes_
            ).index(1)

            probability = (
                model.predict_proba(
                    customer_encoded
                )[0][churn_class_index] * 100
            )

            # DISPLAY RESULTS

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Churn Probability",
                f"{probability:.2f}%"
            )

            col2.metric(
                "Prediction",
                "Likely to Churn"
                if prediction == 1
                else "Likely to Stay"
            )

            st.progress(
                int(round(probability))
            )

            if prediction == 1:

                st.error(
                    "This customer is predicted to churn."
                )

                st.warning(
                    "Consider retention strategies such as "
                    "personalized offers, discounts and "
                    "improved customer support."
                )

            else:

                st.success(
                    "This customer is predicted to stay."
                )

                st.info(
                    "Continue providing good customer service "
                    "to maintain customer satisfaction."
                )

            st.caption(
                "This is a model-based estimate, not a guarantee "
                "of future customer behavior."
            )

        except Exception as e:

            st.error(
                f"Prediction error: {str(e)}"
            )