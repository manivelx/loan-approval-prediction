"""Loan approval prediction with Logistic Regression.

Run from anywhere: the dataset is looked up next to this script.
    python loan_prediction.py
Add --no-plot to skip the chart window (for servers or CI).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "loan_data.csv"

NUMERIC_FEATURES = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
CATEGORICAL_FEATURES = ["education", "self_employed"]


def load_data(path=DATA_PATH):
    """Read the CSV and strip the stray spaces around column names and text values."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.strip()
    df["loan_status"] = df["loan_status"].str.capitalize()
    return df


def build_model():
    """Scaling and encoding live inside the pipeline, so they are fitted on training data only."""
    preprocess = ColumnTransformer(
        [
            ("numbers", StandardScaler(), NUMERIC_FEATURES),
            ("categories", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("classifier", LogisticRegression(max_iter=1000))])


def main(show_plot=True):
    df = load_data()
    print("Dataset preview:")
    print(df.head())

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["loan_status"].map({"Approved": 1, "Rejected": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    model = build_model().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\nModel accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    new_applicant = pd.DataFrame(
        [
            {
                "no_of_dependents": 2,
                "education": "Graduate",
                "self_employed": "No",
                "income_annum": 9600000,
                "loan_amount": 29900000,
                "loan_term": 12,
                "cibil_score": 778,
                "residential_assets_value": 2400000,
                "commercial_assets_value": 17600000,
                "luxury_assets_value": 22700000,
                "bank_asset_value": 8000000,
            }
        ]
    )
    probability = model.predict_proba(new_applicant)[0, 1]
    verdict = "Approved" if probability >= 0.5 else "Rejected"
    print(f"Example applicant: {verdict} (approval probability {probability:.2f})")

    if show_plot:
        plt.scatter(df["cibil_score"], y, c=y, cmap="bwr", alpha=0.4)
        plt.xlabel("CIBIL score")
        plt.ylabel("Loan status (0 = Rejected, 1 = Approved)")
        plt.title("CIBIL score vs loan approval")
        plt.show()


if __name__ == "__main__":
    main(show_plot="--no-plot" not in sys.argv)
