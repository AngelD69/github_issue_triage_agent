"""Rewrite node: adopt the grader's suggested query and bump the retry counter."""

from triage_agent.schemas import TraceStep
from triage_agent.state import TriageState


def rewrite_query(state: TriageState) -> dict:
    """Set `state.query` from `state.grade.suggested_query` and increment retry_count."""
    new_query = (state.grade.suggested_query if state.grade else None) or state.query

    trace = TraceStep(node="rewrite_query", summary=f"query -> {new_query!r}")
    return {
        "query": new_query,
        "retry_count": state.retry_count + 1,
        "trace": [*state.trace, trace],
        "step_count": state.step_count + 1,
    }
