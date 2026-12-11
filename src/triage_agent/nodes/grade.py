"""Grade node: decide whether retrieved docs are good enough to write a reply from.

Stub for Phase 0: always reports insufficient results until retries are
exhausted, so the retry loop (classify -> search -> grade, max 2 retries) is
exercised end-to-end before any real retrieval/grading logic exists.
"""

from triage_agent.schemas import GradedResult
from triage_agent.state import TriageState


def grade(state: TriageState) -> dict:
    """Grade `state.retrieval` (set by search) and bump the retry counter."""
    result = GradedResult(docs=[], is_sufficient=False, reason="stub: no retrieval implemented yet")
    return {"retrieval": result, "search_attempts": state.search_attempts + 1}


def should_retry_search(state: TriageState, max_retries: int) -> bool:
    """True if retrieval was insufficient and the retry budget isn't used up."""
    return (
        state.retrieval is not None
        and not state.retrieval.is_sufficient
        and state.search_attempts <= max_retries
    )
