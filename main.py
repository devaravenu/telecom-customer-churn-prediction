"""
Train the No-Churn Telecom churn model.

Expected input:
    telecom_churn_data.csv

Run:
    python main.py

Output:
    churn_model.joblib

This script follows the feature preparation and selected Decision Tree
configuration used in the project notebook. It fits a deployment model on
the available labeled dataset. The notebook's held-out test metrics remain
the correct project evaluation results; this script does not recalculate
or improve those metrics.
"""

from pathlib import Path
import sys

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


DATA_PATH = Path("telecom_churn_data.csv")
MODEL_PATH = Path("churn_model.joblib")

USAGE_COLUMNS = ["calls_made", "sms_sent", "data_used"]

FEATURE_COLUMNS = [
    "telecom_partner",
    "gender",
    "age",
    "state",
    "city",
    "num_dependents",
    "estimated_salary",
    "calls_made",
    "sms_sent",
    "data_used",
    "calls_made_negative_flag",
    "sms_sent_negative_flag",
    "data_used_negative_flag",
    "registration_year",
    "registration_month",
    "registration_day",
]


def prepare_training_data(df: pd.DataFrame):
    required = [
        "telecom_partner", "gender", "age", "state", "city",
        "num_dependents", "estimated_salary", "calls_made",
        "sms_sent", "data_used", "date_of_registration", "churn"
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = df.copy()

    data["date_of_registration"] = pd.to_datetime(
        data["date_of_registration"], errors="coerce"
    )

    # Match the notebook's negative-usage indicator and missing-value handling.
    for col in USAGE_COLUMNS:
        data[f"{col}_negative_flag"] = (data[col] < 0).astype(int)
        data.loc[data[col] < 0, col] = float("nan")

    data["registration_year"] = data["date_of_registration"].dt.year
    data["registration_month"] = data["date_of_registration"].dt.month
    data["registration_day"] = data["date_of_registration"].dt.day

    X = data[FEATURE_COLUMNS].copy()
    y = pd.to_numeric(data["churn"], errors="coerce")

    valid_target = y.notna() & y.isin([0, 1])
    X = X.loc[valid_target].copy()
    y = y.loc[valid_target].astype(int)

    return X, y


def build_pipeline(X: pd.DataFrame):
    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    # Selected Decision Tree settings from the project notebook.
    classifier = DecisionTreeClassifier(
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", classifier),
    ])


def main():
    if not DATA_PATH.exists():
        print(f"Dataset not found: {DATA_PATH}")
        print("Place telecom_churn_data.csv in the project root folder.")
        sys.exit(1)

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Preparing features...")
    X, y = prepare_training_data(df)

    if y.nunique() != 2:
        raise ValueError("The churn target must contain both classes 0 and 1.")

    print("Training rows:", len(X))
    print("Feature count:", X.shape[1])
    print("Training selected Decision Tree pipeline...")

    model = build_pipeline(X)
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved successfully: {MODEL_PATH}")
    print("You can now start the Streamlit app using:")
    print("streamlit run app.py")


if __name__ == "__main__":
    main()
