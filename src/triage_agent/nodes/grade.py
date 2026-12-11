"""Grade node: decide whether retrieved chunks are good enough to write a reply from.

Stub for Phase 0-1: always reports insufficient results until retries are
exhausted, so the retry loop (search -> grade, max `max_retries` retries) is
exercised end-to-end before any real retrieval/grading logic exists.
"""

from triage_agent.schemas import RetrievalGrade
from triage_agent.state import TriageState


def grade(state: TriageState) -> dict:
    """Grade `state.retrieved_chunks` (set by search) and bump the retry counter."""
    result = RetrievalGrade(
        is_sufficient=False,
        reason="stub: no retrieval implemented yet",
        suggested_query=state.query,
    )
    return {"grade": result, "search_attempts": state.search_attempts + 1}


def should_retry_search(state: TriageState, max_retries: int) -> bool:
    """True if retrieval was insufficient and the retry budget isn't used up."""
    return (
        state.grade is not None
        and not state.grade.is_sufficient
        and state.search_attempts <= max_retries
    )
