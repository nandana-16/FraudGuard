"""Feature preprocessing utilities for FraudGuard."""

from typing import Tuple

import pandas as pd
from sklearn.preprocessing import StandardScaler


def prepare_features(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str = "Class",
) -> Tuple:
    """
    Prepare feature matrices and target vectors.

    The scaler is fitted ONLY on the training data to prevent
    information leakage.

    Parameters
    ----------
    train_df:
        Training dataset.
    validation_df:
        Validation dataset.
    test_df:
        Test dataset.
    target_column:
        Name of the target column.

    Returns
    -------
    X_train, X_validation, X_test, y_train, y_validation, y_test, scaler
    """

    if target_column not in train_df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    X_train = train_df.drop(columns=[target_column])
    X_validation = validation_df.drop(columns=[target_column])
    X_test = test_df.drop(columns=[target_column])

    y_train = train_df[target_column]
    y_validation = validation_df[target_column]
    y_test = test_df[target_column]

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_validation_scaled = scaler.transform(X_validation)

    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_validation_scaled,
        X_test_scaled,
        y_train,
        y_validation,
        y_test,
        scaler,
    )