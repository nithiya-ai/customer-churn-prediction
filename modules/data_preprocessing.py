
import pandas as pd

def preprocess_data(df):

    # Remove customer ID
    df = df.drop(columns=["customerID"])

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Handle missing values
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["TotalCharges"].median()
    )

    # Convert target variable
    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    # Convert categorical columns
    df = pd.get_dummies(
        df,
        drop_first=True,
        dtype=int
    )

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    return X, y