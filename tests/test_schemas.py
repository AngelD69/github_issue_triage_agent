import pytest
from pydantic import ValidationError

from triage_agent.schemas import Classification, IssueCategory


def test_classification_rejects_out_of_range_priority():
    with pytest.raises(ValidationError):
        Classification(category=IssueCategory.BUG, priority=6, reasoning="x")


def test_classification_accepts_valid_priority():
    c = Classification(category=IssueCategory.BUG, priority=3, reasoning="x")
    assert c.priority == 3
