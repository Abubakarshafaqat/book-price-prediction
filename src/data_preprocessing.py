"""Data loading and preprocessing for laptop price prediction."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "laptop_price.csv"

CATEGORICAL_FEATURES = [
    "Company",
    "TypeName",
    "Cpu",
    "Memory",
    "Gpu",
    "OpSys",
    "ScreenResolution",
]
NUMERIC_FEATURES = ["Inches", "Ram", "Weight"]


def load_raw_data(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the Kaggle laptop price dataset."""
    return pd.read_csv(path, encoding="latin-1")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and prepare raw laptop data for modeling."""
    data = df.copy()

    # Drop identifier column — not useful for prediction
    if "laptop_ID" in data.columns:
        data = data.drop(columns=["laptop_ID"])

    # Drop product name — too many unique values, causes overfitting
    if "Product" in data.columns:
        data = data.drop(columns=["Product"])

    # Convert Ram from '8GB' to numeric GB
    data["Ram"] = data["Ram"].astype(str).str.replace("GB", "", regex=False).astype(float)

    # Convert Weight from '1.37kg' to numeric kg
    data["Weight"] = (
        data["Weight"].astype(str).str.replace("kg", "", regex=False).astype(float)
    )

    # Handle missing values
    for col in CATEGORICAL_FEATURES:
        if col in data.columns:
            data[col] = data[col].fillna("Unknown")

    for col in NUMERIC_FEATURES:
        if col in data.columns:
            data[col] = data[col].fillna(data[col].median())

    data = data.dropna(subset=["Price_euros"])

    return data


def build_preprocessor() -> ColumnTransformer:
    """Build sklearn preprocessor for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def get_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Return feature matrix, target vector, and train/test split."""
    cleaned = clean_data(df)
    X = cleaned[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = cleaned["Price_euros"]

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )


def get_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return basic statistics for exploratory analysis."""
    cleaned = clean_data(df)
    summary = cleaned.describe(include="all").T
    summary["missing"] = cleaned.isnull().sum()
    return summary
