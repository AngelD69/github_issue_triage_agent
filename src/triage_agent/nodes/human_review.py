"""Human-review node: pauses the graph for a human decision.

Uses LangGraph's `interrupt()`, which requires the graph to be compiled
with a checkpointer (see checkpoint.py). The run stops here until a caller
resumes it with `graph.invoke(Command(resume=<dict>), config=...)`, where
the dict validates as a ReviewDecision.
"""

from langgraph.types import interrupt

from triage_agent.schemas import ReviewDecision, TraceStep
from triage_agent.state import TriageState


def human_review(state: TriageState) -> dict:
    """Pause the run, surfacing the draft, and wait for a ReviewDecision."""
    payload = {
        "issue_number": state.issue.number,
        "repo": state.issue.repo,
        "classification": state.classification.model_dump() if state.classification else None,
        "draft": state.draft.model_dump() if state.draft else None,
        "agent_decision": state.decision.value if state.decision else None,
    }
    raw = interrupt(payload)
    review = raw if isinstance(raw, ReviewDecision) else ReviewDecision.model_validate(raw)

    trace = TraceStep(
        node="human_review", summary=f"reviewer={review.reviewer} action={review.action.value}"
    )
    return {
        "review": review,
        "trace": [*state.trace, trace],
        "step_count": state.step_count + 1,
    }
