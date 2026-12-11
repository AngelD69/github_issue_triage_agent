"""Classify node: label the issue's category and confidence.

Stub for Phase 0-1: returns a fixed, valid IssueClassification without
calling an LLM. Phase 2 replaces the body with a real Groq call, still
returning this same type.
"""

from triage_agent.schemas import IssueCategory, IssueClassification
from triage_agent.state import TriageState


def classify(state: TriageState) -> dict:
    """Classify the issue in `state.issue` and set `state.classification`."""
    classification = IssueClassification(
        category=IssueCategory.OTHER,
        confidence=0.0,
        short_reason="stub: classification not yet implemented",
    )
    return {"classification": classification}
