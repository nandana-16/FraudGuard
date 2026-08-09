"""Utilities for loading FraudGuard datasets."""

from pathlib import Path

import pandas as pd


def load_transactions(path: str | Path) -> pd.DataFrame:
    """
    Load transaction data from a CSV file.

    Parameters
    ----------
    path:
        Path to the transaction CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded transaction dataset.

    Raises
    ------
    FileNotFoundError
        If the dataset does not exist.
    ValueError
        If the dataset is empty.
    """

    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Transaction dataset not found: {file_path}"
        )

    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            f"Expected a CSV file, received: {file_path.suffix}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("Transaction dataset is empty.")

    return df