"""Utilities for creating leakage-safe train/validation/test splits."""

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_split(
    df: pd.DataFrame,
    target_column: str = "Class",
    test_size: float = 0.15,
    validation_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create a stratified train/validation/test split.

    The target distribution is preserved across all splits.
    """

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")

    if test_size + validation_size >= 1:
        raise ValueError(
            "test_size + validation_size must be less than 1."
        )

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_column],
        random_state=random_state,
    )

    validation_fraction_adjusted = (
        validation_size / (1 - test_size)
    )

    train_df, validation_df = train_test_split(
        train_val_df,
        test_size=validation_fraction_adjusted,
        stratify=train_val_df[target_column],
        random_state=random_state,
    )

    return train_df, validation_df, test_df


def temporal_split(
    df: pd.DataFrame,
    time_column: str = "Time",
    target_column: str = "Class",
    train_size: float = 0.70,
    validation_size: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create a chronological train/validation/test split.

    Earlier transactions are used for training and later
    transactions are reserved for validation and testing.
    """

    if time_column not in df.columns:
        raise ValueError(
            f"Time column '{time_column}' not found."
        )

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    if not 0 < train_size < 1:
        raise ValueError("train_size must be between 0 and 1.")

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")

    if train_size + validation_size >= 1:
        raise ValueError(
            "train_size + validation_size must be less than 1."
        )

    sorted_df = df.sort_values(
        by=time_column
    ).reset_index(drop=True)

    n_rows = len(sorted_df)

    train_end = int(n_rows * train_size)

    validation_end = int(
        n_rows * (train_size + validation_size)
    )

    train_df = sorted_df.iloc[:train_end].copy()

    validation_df = sorted_df.iloc[
        train_end:validation_end
    ].copy()

    test_df = sorted_df.iloc[
        validation_end:
    ].copy()

    return train_df, validation_df, test_df