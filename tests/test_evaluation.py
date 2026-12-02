import pytest
from graphguard.evaluation import evaluate_predictions, threshold_from_validation


def test_metrics_include_confusion_and_error_counts():
    m = evaluate_predictions([0, 0, 1, 1], [.1, .8, .7, .2], .5)
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]
    assert m["false_positives"] == 1 and m["false_negatives"] == 1
    assert m["pr_auc"] is not None


def test_probability_validation():
    with pytest.raises(ValueError, match="probabilities"):
        evaluate_predictions([0, 1], [-.1, .9])


def test_validation_threshold_is_bounded():
    threshold = threshold_from_validation([0, 0, 1, 1], [.1, .3, .6, .9])
    assert 0 <= threshold <= 1
