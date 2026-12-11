"""Confidence node: decide if the draft needs human review.

Stub for Phase 0-1: always flags for human review, consistent with
DRAFT-ONLY mode until real confidence scoring is implemented. Phase 2+
compares `state.draft.confidence` against `Settings.confidence_threshold`.
"""

from triage_agent.state import TriageState


def confidence(state: TriageState) -> dict:
    """Decide whether `state.draft` needs human review."""
    return {"needs_human_review": True}
