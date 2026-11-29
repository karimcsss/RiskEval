
import pytest

from riskeval.metrics.classification import evaluate_classification
import numpy as np

def test_basic_metrics():
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]

    result = evaluate_classification(y_true, y_pred)

    assert result["accuracy"] == 0.75
    assert result["precision"] == 1.0
    assert result["recall"] == 0.5
    assert result["f1"] == pytest.approx(2 / 3)


def test_auc_metrics():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    y_score = [0.1, 0.3, 0.7, 0.9]

    result = evaluate_classification(y_true, y_pred, y_score)

    assert result["roc_auc"] == 1.0
    assert result["pr_auc"] == 1.0


def test_without_scores():
    result = evaluate_classification(
        [0, 1, 0],
        [0, 1, 1]
    )

    assert "roc_auc" not in result
    assert "pr_auc" not in result


def test_invalid_inputs():
    with pytest.raises(ValueError):
        evaluate_classification([0, 1], [0])

    with pytest.raises(ValueError):
        evaluate_classification([0, 2], [0, 1])

def test_single_class_without_scores():
    result = evaluate_classification(
        [0, 0, 0],
        [0, 0, 1]
    )

    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_single_class_with_scores():
    with pytest.raises(ValueError):
        evaluate_classification(
            [0, 0, 0],
            [0, 0, 1],
            [0.1, 0.2, 0.8]
        )


def test_invalid_scores():
    with pytest.raises(ValueError):
        evaluate_classification(
            [0, 1],
            [0, 1],
            [0.2, np.nan]
        )


def test_invalid_score_length():
    with pytest.raises(ValueError):
        evaluate_classification(
            [0, 1],
            [0, 1],
            [0.2]
        )


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        evaluate_classification(
            [[0, 1]],
            [[0, 1]]
        )
