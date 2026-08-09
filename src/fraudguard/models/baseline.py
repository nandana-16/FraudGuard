"""Baseline machine-learning models for FraudGuard."""

from sklearn.linear_model import LogisticRegression


def create_logistic_regression(
    class_weight: str | None = None,
    random_state: int = 42,
) -> LogisticRegression:
    """
    Create a Logistic Regression classifier.

    Parameters
    ----------
    class_weight:
        Class weighting strategy.
    random_state:
        Random seed.

    Returns
    -------
    LogisticRegression
        Configured classifier.
    """

    return LogisticRegression(
        class_weight=class_weight,
        random_state=random_state,
        max_iter=1000,
        solver="lbfgs",
    )