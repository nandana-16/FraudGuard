"""XGBoost hyperparameter tuning utilities."""

from itertools import product

from xgboost import XGBClassifier

from fraudguard.evaluation.metrics import (
    select_threshold_by_recall,
)


def tune_xgboost(
    X_train,
    y_train,
    X_validation,
    y_validation,
    scale_pos_weight,
    parameter_grid,
    minimum_recall=0.90,
    random_state=42,
):
    """
    Evaluate XGBoost configurations on the validation set.

    The selected configuration maximizes precision subject to
    a minimum recall constraint.
    """

    results = []

    parameter_names = list(parameter_grid.keys())
    parameter_values = list(parameter_grid.values())

    for values in product(*parameter_values):
        params = dict(zip(parameter_names, values))

        model = XGBClassifier(
            n_estimators=300,
            objective="binary:logistic",
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
            **params,
        )

        model.fit(
            X_train,
            y_train,
        )

        validation_probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        try:
            best_threshold, _ = select_threshold_by_recall(
                y_validation,
                validation_probabilities,
                minimum_recall=minimum_recall,
            )
        except ValueError:
            # This configuration cannot satisfy the required recall.
            print(
                f"Skipping configuration: {params} "
                f"(recall < {minimum_recall:.0%})"
            )
            continue

        if best_threshold is None:
            continue

        results.append({
            **params,
            "threshold": best_threshold["threshold"],
            "precision": best_threshold["precision"],
            "recall": best_threshold["recall"],
            "f1": best_threshold["f1"],
            "pr_auc": best_threshold["pr_auc"],
            "roc_auc": best_threshold["roc_auc"],
            "false_positive_rate": (
                best_threshold["false_positive_rate"]
            ),
        })

    return results