"""XGBoost model utilities for FraudGuard."""

from pathlib import Path

from xgboost import XGBClassifier


def create_xgboost_classifier(
    scale_pos_weight: float,
    random_state: int = 42,
) -> XGBClassifier:
    """
    Create the baseline XGBoost classifier.

    Parameters
    ----------
    scale_pos_weight:
        Ratio of negative to positive training examples.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    XGBClassifier
        Configured baseline XGBoost classifier.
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


def create_final_xgboost_classifier(
    scale_pos_weight: float,
    random_state: int = 42,
) -> XGBClassifier:
    """
    Create the final tuned XGBoost classifier.

    The hyperparameters were selected using the validation set
    under a minimum-recall constraint.

    Parameters
    ----------
    scale_pos_weight:
        Ratio of negative to positive training examples.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    XGBClassifier
        Configured final XGBoost classifier.
    """

    return XGBClassifier(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.025,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
    )


def save_xgboost_model(
    model: XGBClassifier,
    path: str = "models/final_xgboost.json",
) -> None:

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model.save_model(path)

    print(f"Model saved to: {path}")


def load_xgboost_model(
    path: str | Path,
) -> XGBClassifier:
    """
    Load a previously saved XGBoost model.

    Parameters
    ----------
    path:
        Path to the saved XGBoost model.

    Returns
    -------
    XGBClassifier
        Loaded XGBoost classifier.
    """

    model = XGBClassifier()
    model.load_model(path)

    return model