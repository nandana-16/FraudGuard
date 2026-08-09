"""Evaluation metrics for fraud detection models."""
import numpy as np
import pandas as pd
from typing import Dict

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(
    y_true,
    probabilities,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Calculate fraud detection evaluation metrics.
    """

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
    ).ravel()

    false_positive_rate = fp / (fp + tn)

    return {
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "pr_auc": average_precision_score(
            y_true,
            probabilities,
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),
        "false_positive_rate": false_positive_rate,
    }
def select_threshold_by_recall(
    y_true,
    probabilities,
    minimum_recall: float = 0.90,
):
    """
    Select the threshold with the highest precision while
    maintaining the required minimum recall.
    """

    thresholds = np.linspace(
        0.01,
        0.99,
        99,
    )

    results = []

    for threshold in thresholds:
        metrics = evaluate_predictions(
            y_true,
            probabilities,
            threshold=threshold,
        )

        results.append({
            "threshold": threshold,
            **metrics,
        })

    threshold_df = pd.DataFrame(results)

    eligible = threshold_df[
        threshold_df["recall"] >= minimum_recall
    ]

    if eligible.empty:
        raise ValueError(
            "No threshold satisfies the minimum recall requirement."
        )

    best_row = eligible.loc[
        eligible["precision"].idxmax()
    ]

    return best_row, threshold_df