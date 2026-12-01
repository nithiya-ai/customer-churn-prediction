
import sqlite3
import json
from datetime import datetime
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "prediction_history.db"


def get_connection():
    return sqlite3.connect(DATABASE_PATH)


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_date TEXT NOT NULL,
                customer_details TEXT NOT NULL,
                prediction TEXT NOT NULL,
                churn_probability REAL NOT NULL,
                risk_category TEXT NOT NULL
            )
        """)


def save_prediction(customer_details, prediction,
                    churn_probability, risk_category):

    customer_json = json.dumps(
        customer_details, ensure_ascii=False
    )

    prediction_date = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO prediction_history (
                prediction_date,
                customer_details,
                prediction,
                churn_probability,
                risk_category
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            prediction_date,
            customer_json,
            str(prediction),
            float(churn_probability),
            str(risk_category)
        ))


def get_prediction_history():

    with get_connection() as connection:
        history = pd.read_sql_query("""
            SELECT *
            FROM prediction_history
            ORDER BY id DESC
        """, connection)

    if not history.empty:
        details = (
            history["customer_details"]
            .apply(json.loads)
            .apply(pd.Series)
        )

        history = pd.concat([
            history.drop(columns=["customer_details"]),
            details
        ], axis=1)

    return history