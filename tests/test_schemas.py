import pytest
from pydantic import ValidationError

from triage_agent.schemas import IssueCategory, IssueClassification


def test_classification_rejects_out_of_range_confidence():
    with pytest.raises(ValidationError):
        IssueClassification(category=IssueCategory.BUG, confidence=1.5, short_reason="x")


def test_classification_accepts_valid_confidence():
    c = IssueClassification(category=IssueCategory.BUG, confidence=0.8, short_reason="x")
    assert c.confidence == 0.8
