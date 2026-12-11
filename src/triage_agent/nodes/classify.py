"""Classify node: label the issue's category and priority.

Stub for Phase 0: returns a fixed, valid Classification without calling an LLM.
Phase 1 replaces the body with a real Groq call, still returning this same type.
"""

from triage_agent.schemas import Classification, IssueCategory
from triage_agent.state import TriageState


def classify(state: TriageState) -> dict:
    """Classify the issue in `state.issue` and set `state.classification`."""
    classification = Classification(
        category=IssueCategory.OTHER,
        priority=1,
        reasoning="stub: classification not yet implemented",
    )
    return {"classification": classification}
