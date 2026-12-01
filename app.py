import os
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.data_loader import load_data
from database import (
    initialize_database,
    save_prediction,
    get_prediction_history
)

# ==========================================================
# 1. PAGE CONFIGURATION AND DATABASE
# ==========================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Create the prediction-history table if it does not exist.
initialize_database()

st.title("📊 Customer Churn Prediction System")
st.caption("Machine Learning Powered Customer Retention Analytics")

# ==========================================================
# 2. PROJECT PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "dataset", "telecom_churn.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "tuned_best_churn_model.pkl")
COLUMNS_PATH = os.path.join(BASE_DIR, "models", "tuned_model_columns.pkl")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ==========================================================
# 3. LOAD AND VALIDATE DATASET
# ==========================================================

if not os.path.exists(DATA_PATH):
    st.error(f"Dataset not found: {DATA_PATH}")
    st.info(
        "Make sure telecom_churn.csv is inside the dataset folder "
        "in your project."
    )
    st.stop()

try:
    df = load_data(DATA_PATH)
except Exception as error:
    st.error(f"Could not load the dataset: {error}")
    st.stop()

required_columns = {
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
}

missing_columns = required_columns.difference(df.columns)

if missing_columns:
    st.error(
        f"Dataset is missing these required columns: "
        f"{sorted(missing_columns)}"
    )
    st.stop()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

# ==========================================================
# 4. SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Data Exploration",
        "Model Training",
        "Model Evaluation",
        "Feature Importance",
        "Model Comparison",
        "Churn Prediction",
        "Prediction History"
    ]
)

# ==========================================================
# 5. DASHBOARD
# ==========================================================

if page == "Dashboard":
    st.header("Business Overview")

    total_customers = len(df)
    churned = int(
        (df["Churn"].astype(str).str.strip() == "Yes").sum()
    )
    active = int(
        (df["Churn"].astype(str).str.strip() == "No").sum()
    )
    churn_rate = (
        churned / total_customers * 100
        if total_customers else 0
    )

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

    pie_fig = px.pie(
        churn_data,
        names="Customer Status",
        values="Customers",
        hole=0.5,
        title="Customer Retention Overview"
    )
    st.plotly_chart(pie_fig, use_container_width=True)

    st.subheader("Churn by Contract Type")

    contract_data = (
        df.groupby(["Contract", "Churn"])
        .size()
        .reset_index(name="Customers")
    )

    contract_fig = px.bar(
        contract_data,
        x="Contract",
        y="Customers",
        color="Churn",
        barmode="group",
        title="Customer Churn Across Contract Types"
    )
    st.plotly_chart(contract_fig, use_container_width=True)

    st.success("Dataset successfully loaded!")

# ==========================================================
# 6. DATA EXPLORATION
# ==========================================================

elif page == "Data Exploration":
    st.header("Data Exploration")

    st.subheader("Customer Records")
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    col1.metric("Total Rows", f"{df.shape[0]:,}")
    col2.metric("Total Columns", df.shape[1])

    st.subheader("Missing Values")
    missing_data = (
        df.isnull()
        .sum()
        .rename_axis("Column")
        .reset_index(name="Missing Values")
    )
    st.dataframe(missing_data, use_container_width=True)

    st.subheader("Churn Distribution")
    churn_counts = (
        df["Churn"]
        .value_counts(dropna=False)
        .rename_axis("Churn")
        .reset_index(name="Customers")
    )
    st.dataframe(churn_counts, use_container_width=True)

    st.subheader("Duplicate Records")
    st.write(f"Total duplicate records: {df.duplicated().sum():,}")

# ==========================================================
# 7. MODEL TRAINING
# ==========================================================

elif page == "Model Training":
    st.header("Model Training")
    st.write("Hyperparameter-tuned Random Forest Machine Learning Model")

    model_exists = os.path.exists(MODEL_PATH)
    columns_exist = os.path.exists(COLUMNS_PATH)

    if model_exists and columns_exist:
        st.success("Tuned Random Forest model is available.")
        st.success("Tuned model feature columns are available.")
        st.info(
            "The app is configured to use the saved tuned Random Forest model. "
            "To train or tune it again, run the model tuning script "
            "from the project root."
        )
        st.code(
            "python modules/tune_models.py",
            language="powershell"
        )
    else:
        st.warning("The tuned model files were not found.")
        st.code(
            "python modules/tune_models.py",
            language="powershell"
        )
        st.caption(
            "Run the command from the project root after activating "
            "your virtual environment."
        )

# ==========================================================
# 8. MODEL EVALUATION
# ==========================================================

elif page == "Model Evaluation":
    st.header("Model Evaluation")

    tuned_comparison_path = os.path.join(
        RESULTS_DIR, "tuned_model_comparison.csv"
    )

    if os.path.exists(MODEL_PATH) and os.path.exists(COLUMNS_PATH):
        st.success("Tuned Random Forest model files are available.")

        if os.path.exists(tuned_comparison_path):
            try:
                tuned_df = pd.read_csv(tuned_comparison_path)

                # Support common F1 column labels used by training reports.
                f1_column = next(
                    (name for name in ["F1 Score", "F1-score", "F1"]
                     if name in tuned_df.columns),
                    None
                )

                if f1_column is None:
                    st.warning(
                        "The tuned comparison file does not contain an F1 column. "
                        "Please check results/tuned_model_comparison.csv."
                    )
                else:
                    rf_rows = tuned_df[
                        tuned_df["Model"].astype(str).str.strip().str.lower()
                        == "random forest"
                    ]

                    if not rf_rows.empty:
                        rf_metrics = rf_rows.iloc[0]

                        def display_metric(value):
                            number = pd.to_numeric(value, errors="coerce")
                            if pd.isna(number):
                                return "N/A"
                            if number > 1:
                                number = number / 100
                            return f"{number:.2%}"

                        st.subheader("Tuned Random Forest Performance")
                        st.caption(
                            "Metrics are read from the tuned model evaluation report."
                        )

                        col1, col2, col3 = st.columns(3)
                        col1.metric("Accuracy", display_metric(rf_metrics.get("Accuracy")))
                        col2.metric("Precision", display_metric(rf_metrics.get("Precision")))
                        col3.metric("Recall", display_metric(rf_metrics.get("Recall")))

                        col4, col5 = st.columns(2)
                        col4.metric("F1-score", display_metric(rf_metrics.get(f1_column)))
                        col5.metric("ROC-AUC", display_metric(rf_metrics.get("ROC-AUC")))
                    else:
                        st.warning(
                            "Random Forest results were not found in the tuned comparison CSV."
                        )

                st.subheader("Tuned Model Comparison Results")
                st.dataframe(tuned_df, use_container_width=True, hide_index=True)

            except Exception as error:
                st.error(f"Could not read tuned model metrics: {error}")
        else:
            st.warning(
                "Tuned model comparison report not found. "
                "Run the tuning script first."
            )

        st.divider()
        st.subheader("Tuned Model Evaluation Charts")

        evaluation_images = [
            (
                "tuned_random_forest_confusion_matrix.png",
                "Tuned Random Forest Confusion Matrix",
                "Shows correct and incorrect predictions for the tuned Random Forest model."
            ),
            (
                "tuned_models_roc_curve.png",
                "ROC Curve - Four Tuned Algorithms",
                "Compares the ability of all four tuned algorithms to distinguish churn from non-churn."
            )
        ]

        for image_name, image_title, description in evaluation_images:
            image_path = os.path.join(RESULTS_DIR, image_name)
            st.markdown(f"**{image_title}**")
            st.caption(description)

            if os.path.exists(image_path):
                st.image(image_path, use_container_width=True)
            else:
                st.warning(
                    f"{image_name} was not found. Run "
                    "python modules/evaluate_tuned_models.py"
                )
    else:
        st.warning("Tuned model files not found. Run model tuning first.")
        st.code(
            "python modules/tune_models.py",
            language="powershell"
        )

# ==========================================================
# 9. FEATURE IMPORTANCE
# ==========================================================

elif page == "Feature Importance":
    st.header("Feature Importance Analysis")

    feature_path = os.path.join(RESULTS_DIR, "feature_importance.csv")

    if not os.path.exists(feature_path):
        st.warning("Feature importance file was not found.")
        st.code(
            "python modules/feature_importance.py",
            language="powershell"
        )
    else:
        try:
            importance_df = pd.read_csv(feature_path)
        except Exception as error:
            st.error(f"Could not read feature importance file: {error}")
            st.stop()

        expected_columns = {"Feature", "Importance_Percentage"}

        if not expected_columns.issubset(importance_df.columns):
            st.error(
                "The CSV must contain 'Feature' and "
                "'Importance_Percentage' columns."
            )
        else:
            importance_df["Importance_Percentage"] = pd.to_numeric(
                importance_df["Importance_Percentage"],
                errors="coerce"
            )
            importance_df = importance_df.dropna(
                subset=["Importance_Percentage"]
            )

            top_features = (
                importance_df
                .sort_values("Importance_Percentage", ascending=False)
                .head(15)
            )

            st.subheader("Top 15 Important Features")

            feature_fig = px.bar(
                top_features.sort_values("Importance_Percentage"),
                x="Importance_Percentage",
                y="Feature",
                orientation="h",
                title="Customer Churn Feature Importance",
                labels={
                    "Importance_Percentage": "Importance (%)",
                    "Feature": "Customer Feature"
                }
            )
            st.plotly_chart(feature_fig, use_container_width=True)

            st.subheader("Feature Importance Records")
            st.dataframe(top_features, use_container_width=True)

            st.download_button(
                "Download Feature Importance CSV",
                data=importance_df.to_csv(index=False).encode("utf-8"),
                file_name="feature_importance.csv",
                mime="text/csv"
            )

# ==========================================================
# 10. MODEL COMPARISON
# ==========================================================

elif page == "Model Comparison":
    st.header("Machine Learning Model Comparison")
    st.write(
        "Compare Logistic Regression, Decision Tree, Random Forest and "
        "XGBoost using the evaluation results saved during model training."
    )

    comparison_path = os.path.join(RESULTS_DIR, "tuned_model_comparison.csv")

    if not os.path.exists(comparison_path):
        st.warning("The model comparison report was not found.")
        st.info("Train the models first by running this command from the project root:")
        st.code("python modules\\tune_models.py", language="powershell")
    else:
        try:
            comparison_df = pd.read_csv(comparison_path)
        except Exception as error:
            st.error(f"Could not read the model comparison report: {error}")
            st.stop()

        # The tuning script may label the F1 column as "F1" or "F1 Score".
        f1_column = next(
            (name for name in ["F1 Score", "F1-score", "F1"]
             if name in comparison_df.columns),
            None
        )

        required_metrics = {"Model", "Accuracy", "Precision", "Recall", "ROC-AUC"}
        missing_metrics = required_metrics.difference(comparison_df.columns)

        if f1_column is None:
            missing_metrics.add("F1 / F1 Score")

        if missing_metrics:
            st.error(
                "The tuned comparison CSV is missing required columns: "
                f"{sorted(missing_metrics)}"
            )
        elif comparison_df.empty:
            st.info("The tuned model comparison report contains no results yet.")
        else:
            # Standardize the F1 heading for the charts below.
            if f1_column != "F1 Score":
                comparison_df = comparison_df.rename(
                    columns={f1_column: "F1 Score"}
                )

            metric_columns = [
                "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"
            ]

            for column in metric_columns:
                comparison_df[column] = pd.to_numeric(
                    comparison_df[column], errors="coerce"
                )

            comparison_df = comparison_df.dropna(subset=metric_columns)

            # Normalize metrics to 0-1 for consistent chart formatting.
            for column in metric_columns:
                if not comparison_df.empty and comparison_df[column].max() > 1:
                    comparison_df[column] = comparison_df[column] / 100

            if comparison_df.empty:
                st.error("No valid numeric tuned-model metrics were found in the CSV.")
            else:
                best_row = comparison_df.loc[
                    comparison_df["F1 Score"].idxmax()
                ]

                st.subheader("Best Tuned Model Based on F1 Score")
                best_col1, best_col2, best_col3 = st.columns(3)
                best_col1.metric("Best Model", str(best_row["Model"]))
                best_col2.metric("F1 Score", f"{best_row['F1 Score']:.2%}")
                best_col3.metric("Accuracy", f"{best_row['Accuracy']:.2%}")

                st.divider()
                st.subheader("Tuned Model Performance Summary")
                display_df = comparison_df.copy()
                for column in metric_columns:
                    display_df[column] = display_df[column].map(
                        lambda value: f"{value:.2%}"
                    )
                st.dataframe(
                    display_df, use_container_width=True, hide_index=True
                )

                st.subheader("1. Accuracy Comparison")
                accuracy_fig = px.bar(
                    comparison_df, x="Model", y="Accuracy", color="Model",
                    text=comparison_df["Accuracy"].map(
                        lambda value: f"{value:.2%}"
                    ),
                    title="Accuracy by Tuned Machine Learning Algorithm"
                )
                accuracy_fig.update_layout(
                    yaxis_tickformat=".0%", showlegend=False
                )
                st.plotly_chart(accuracy_fig, use_container_width=True)

                st.subheader("2. Precision, Recall and F1 Score")
                performance_df = comparison_df.melt(
                    id_vars="Model",
                    value_vars=["Precision", "Recall", "F1 Score"],
                    var_name="Metric",
                    value_name="Score"
                )
                performance_fig = px.bar(
                    performance_df, x="Model", y="Score", color="Metric",
                    barmode="group",
                    title="Precision, Recall and F1 Score - Tuned Models"
                )
                performance_fig.update_layout(yaxis_tickformat=".0%")
                st.plotly_chart(performance_fig, use_container_width=True)

                st.subheader("3. ROC-AUC Comparison")
                roc_fig = px.bar(
                    comparison_df, x="Model", y="ROC-AUC", color="Model",
                    text=comparison_df["ROC-AUC"].map(
                        lambda value: f"{value:.2%}"
                    ),
                    title="ROC-AUC by Tuned Machine Learning Algorithm"
                )
                roc_fig.update_layout(
                    yaxis_tickformat=".0%", showlegend=False
                )
                st.plotly_chart(roc_fig, use_container_width=True)

                st.download_button(
                    label="Download Tuned Model Comparison CSV",
                    data=comparison_df.to_csv(index=False).encode("utf-8"),
                    file_name="tuned_model_comparison_report.csv",
                    mime="text/csv"
                )

                st.caption(
                    "These metrics are loaded from "
                    "results/tuned_model_comparison.csv. "
                    "This page does not retrain the models."
                )

# ==========================================================
# 11. CUSTOMER CHURN PREDICTION
# ==========================================================

elif page == "Churn Prediction":
    st.header("Customer Churn Prediction")
    st.write(
        "Enter customer details to estimate the probability "
        "that the customer will leave the service."
    )

    if not os.path.exists(MODEL_PATH):
        st.error("Optimized model file not found.")
        st.code(
            "python modules/tune_models.py",
            language="powershell"
        )
        st.stop()

    if not os.path.exists(COLUMNS_PATH):
        st.error("Tuned model feature columns file not found.")
        st.code(
            "python modules/tune_models.py",
            language="powershell"
        )
        st.stop()

    try:
        model = joblib.load(MODEL_PATH)
        model_columns = joblib.load(COLUMNS_PATH)
    except Exception as error:
        st.error(f"Could not load the model files: {error}")
        st.stop()

    # The form choices match the values in the IBM Telco dataset.
    with st.form("customer_prediction_form"):
        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No"
            )
            partner = st.selectbox("Has Partner", ["Yes", "No"])

        with col2:
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (Months)", 0, 72, 12)

        st.divider()
        st.subheader("Services Information")

        col1, col2 = st.columns(2)

        with col1:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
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
                ["Month-to-month", "One year", "Two year"]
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
                value=70.0,
                step=1.0
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=100000.0,
                value=840.0,
                step=1.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:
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
            # Prepare training features using the same input columns.
            training_features = df.drop(
                columns=["customerID", "Churn"]
            ).copy()

            training_features["TotalCharges"] = pd.to_numeric(
                training_features["TotalCharges"],
                errors="coerce"
            )
            median_total_charges = training_features["TotalCharges"].median()

            training_features["TotalCharges"] = (
                training_features["TotalCharges"].fillna(
                    median_total_charges
                )
            )

            customer_data["TotalCharges"] = pd.to_numeric(
                customer_data["TotalCharges"],
                errors="coerce"
            ).fillna(median_total_charges)

            # Validate categorical values against the dataset.
            numeric_columns = {
                "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"
            }

            for column in customer_data.columns:
                if column not in numeric_columns:
                    allowed_values = set(
                        training_features[column].dropna().unique()
                    )
                    input_value = customer_data.at[0, column]

                    if input_value not in allowed_values:
                        raise ValueError(
                            f"'{input_value}' is not a valid value for "
                            f"{column}. Expected one of: "
                            f"{sorted(allowed_values)}"
                        )

            # Encode training and new-customer rows together so that
            # categorical dummy columns are aligned.
            combined_data = pd.concat(
                [training_features, customer_data],
                ignore_index=True
            )

            combined_encoded = pd.get_dummies(
                combined_data,
                drop_first=True,
                dtype=int
            )

            customer_encoded = combined_encoded.iloc[[-1]].reindex(
                columns=model_columns,
                fill_value=0
            )

            # Confirm the input feature count matches the trained model.
            if hasattr(model, "n_features_in_"):
                if customer_encoded.shape[1] != model.n_features_in_:
                    raise ValueError(
                        "The saved tuned feature-column file does not match "
                        "the model. Retrain the optimized model and "
                        "regenerate both tuned model files."
                    )

            prediction = int(model.predict(customer_encoded)[0])

            if not hasattr(model, "predict_proba"):
                raise ValueError(
                    "This model does not support probability predictions."
                )

            classes = list(model.classes_)

            if 1 not in classes:
                raise ValueError(
                    "The model does not contain churn class 1. "
                    "Check the target encoding used during training."
                )

            churn_class_index = classes.index(1)

            probability = float(
                model.predict_proba(customer_encoded)[0][churn_class_index]
                * 100
            )
            probability = max(0.0, min(100.0, probability))

            # Display prediction results.
            st.divider()
            st.subheader("Prediction Results")

            result_col1, result_col2 = st.columns(2)

            result_col1.metric(
                "Churn Probability",
                f"{probability:.2f}%"
            )
            result_col2.metric(
                "Prediction",
                "Likely to Churn" if prediction == 1 else "Likely to Stay"
            )

            st.progress(int(round(probability)))

            # Assign the illustrative business risk category.
            st.subheader("Customer Risk Analysis")

            if probability < 30:
                risk_category = "Low Risk"
                st.success(
                    "Low Risk — the model estimates a lower chance of churn."
                )
                st.info(
                    "Suggested action: maintain service quality and "
                    "continue regular customer engagement."
                )

            elif probability < 60:
                risk_category = "Medium Risk"
                st.warning(
                    "Medium Risk — the customer may need additional attention."
                )
                st.info(
                    "Suggested action: review customer feedback, service "
                    "usage and support history."
                )

            else:
                risk_category = "High Risk"
                st.error(
                    "High Risk — the model estimates a higher chance of churn."
                )
                st.info(
                    "Suggested action: consider timely outreach, resolving "
                    "service issues and suitable retention offers."
                )

            # Save this submitted prediction in the SQLite database.
            save_prediction(
                customer_details=customer_data.iloc[0].to_dict(),
                prediction=(
                    "Likely to Churn"
                    if prediction == 1
                    else "Likely to Stay"
                ),
                churn_probability=probability,
                risk_category=risk_category
            )

            st.success("Prediction saved successfully!")
            st.metric("Customer Risk Category", risk_category)

            st.caption(
                "Risk bands (below 30%, 30–59.99%, and 60% or above) are "
                "illustrative thresholds chosen for this app. The prediction "
                "is a model-based estimate, not a guarantee of future behavior."
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")
            st.caption(
                "If the error mentions mismatched features, retrain the "
                "tuned model and regenerate its feature-column file."
            )

# ==========================================================
# 12. PREDICTION HISTORY
# ==========================================================

elif page == "Prediction History":
    st.header("Customer Prediction History")
    st.write(
        "View all customer churn predictions saved in the database."
    )

    try:
        history = get_prediction_history()

        if history.empty:
            st.info(
                "No prediction history found. "
                "Please make a customer prediction first."
            )
        else:
            st.subheader("Saved Predictions")

            col1, col2 = st.columns(2)
            col1.metric("Total Predictions", f"{len(history):,}")

            if "risk_category" in history.columns:
                high_risk_count = int(
                    (history["risk_category"] == "High Risk").sum()
                )
                col2.metric("High-Risk Predictions", high_risk_count)

            st.dataframe(
                history,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                label="Download Prediction History CSV",
                data=history.to_csv(index=False).encode("utf-8"),
                file_name="prediction_history.csv",
                mime="text/csv"
            )

    except Exception as error:
        st.error(f"Could not load prediction history: {error}")