"""Validation utilities for transaction datasets."""

import pandas as pd


REQUIRED_COLUMNS = {
    "Time",
    "Amount",
    "Class",
}


def validate_columns(df: pd.DataFrame) -> None:
    """Validate that all required columns are present."""

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )


def validate_target(df: pd.DataFrame) -> None:
    """Validate the fraud target column."""

    if df["Class"].isna().any():
        raise ValueError("Target column contains missing values.")

    unique_classes = set(df["Class"].unique())

    if not unique_classes.issubset({0, 1}):
        raise ValueError(
            f"Unexpected target values: {sorted(unique_classes)}"
        )


def validate_dataset(df: pd.DataFrame) -> None:
    """Run all dataset validation checks."""

    if df.empty:
        raise ValueError("Dataset is empty.")

    validate_columns(df)
    validate_target(df)