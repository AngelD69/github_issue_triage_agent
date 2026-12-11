"""Confidence node: score the draft and decide if it needs human review.

Stub for Phase 0: always flags for human review, consistent with DRAFT-ONLY
mode until real confidence scoring is implemented.
"""

from triage_agent.schemas import ConfidenceCheck
from triage_agent.state import TriageState


def confidence(state: TriageState) -> dict:
    """Score `state.draft` and decide whether it needs human review."""
    check = ConfidenceCheck(score=0.0, needs_human_review=True)
    return {"confidence": check}
