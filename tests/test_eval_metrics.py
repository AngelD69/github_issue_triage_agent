import pytest
from eval.metrics import (
    classification_accuracy,
    duplicate_precision_recall,
    groundedness_rate,
    mean,
    retrieval_hit_rate,
)


def test_classification_accuracy():
    acc = classification_accuracy(["bug", "bug", "other"], ["bug", "other", "other"])
    assert acc == pytest.approx(2 / 3)


def test_classification_accuracy_empty_is_none():
    assert classification_accuracy([], []) is None


def test_duplicate_precision_recall():
    pr = duplicate_precision_recall([True, True, False, False], [True, False, False, True])
    assert pr.precision == 0.5
    assert pr.recall == 0.5


def test_duplicate_precision_recall_no_predicted_positives():
    pr = duplicate_precision_recall([False, False], [True, False])
    assert pr.precision is None
    assert pr.recall == 0.0


def test_retrieval_hit_rate():
    assert retrieval_hit_rate([True, False, True, True]) == 0.75
    assert retrieval_hit_rate([]) is None


def test_groundedness_rate():
    assert groundedness_rate([True, False]) == 0.5
    assert groundedness_rate([]) is None


def test_mean():
    assert mean([1.0, 2.0, 3.0]) == 2.0
    assert mean([]) is None
