"""XGBoost model utilities for FraudGuard."""

from xgboost import XGBClassifier


def create_xgboost_classifier(
    scale_pos_weight: float,
    random_state: int = 42,
) -> XGBClassifier:
    """
    Create an XGBoost classifier for imbalanced fraud detection.

    Parameters
    ----------
    scale_pos_weight:
        Ratio of negative to positive training examples.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    XGBClassifier
        Configured XGBoost classifier.
    """

    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
    )