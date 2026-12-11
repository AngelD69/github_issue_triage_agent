"""Metric functions for eval/run_eval.py.

Each returns None when there are no eligible samples, rather than a
misleading 0.0 (e.g. duplicate precision with zero predicted positives).
"""

from dataclasses import dataclass


def classification_accuracy(predicted: list[str], true: list[str]) -> float | None:
    if not predicted:
        return None
    correct = sum(p == t for p, t in zip(predicted, true, strict=True))
    return correct / len(predicted)


@dataclass
class PrecisionRecall:
    precision: float | None
    recall: float | None


def duplicate_precision_recall(predicted: list[bool], true: list[bool]) -> PrecisionRecall:
    pairs = list(zip(predicted, true, strict=True))
    tp = sum(p and t for p, t in pairs)
    fp = sum(p and not t for p, t in pairs)
    fn = sum((not p) and t for p, t in pairs)

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    return PrecisionRecall(precision=precision, recall=recall)


def retrieval_hit_rate(hits: list[bool]) -> float | None:
    if not hits:
        return None
    return sum(hits) / len(hits)


def groundedness_rate(is_grounded_flags: list[bool]) -> float | None:
    if not is_grounded_flags:
        return None
    return sum(is_grounded_flags) / len(is_grounded_flags)


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)
