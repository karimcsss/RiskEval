
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


def evaluate_classification(y_true, y_pred, y_score=None):
    """
    Evaluate a binary classification model.

    Parameters
    ----------
    y_true : array-like
        True binary labels (0 and 1).

    y_pred : array-like
        Predicted binary labels (0 and 1).

    y_score : array-like, optional
        Continuous scores for the positive class.
        Can be probabilities or decision scores.

    Returns
    -------
    dict
        Classification metrics.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Validate dimensions
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional.")

    # Validate lengths
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Inputs must have the same non-zero length.")

    # Validate missing and infinite values
    if not np.isfinite(y_true).all():
        raise ValueError("y_true must contain only finite values.")

    if not np.isfinite(y_pred).all():
        raise ValueError("y_pred must contain only finite values.")

    # Validate binary labels
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only binary labels (0 and 1).")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("y_pred must contain only binary labels (0 and 1).")

    # Classical metrics
    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
    }

    # Ranking metrics
    if y_score is not None:

        y_score = np.asarray(y_score)

        if y_score.ndim != 1 or len(y_score) != len(y_true):
            raise ValueError(
                "y_score must be one-dimensional and match y_true."
            )

        if not np.issubdtype(y_score.dtype, np.number):
            raise ValueError("y_score must contain numerical values.")

        if not np.isfinite(y_score).all():
            raise ValueError("y_score must contain only finite values.")

        if np.unique(y_true).size < 2:
            raise ValueError(
                "ROC-AUC and PR-AUC require both classes in y_true."
            )

        results["roc_auc"] = roc_auc_score(y_true, y_score)

        results["pr_auc"] = average_precision_score(
            y_true, y_score
        )

    return results
