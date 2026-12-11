"""Confidence node: decide whether the draft needs human review."""

from triage_agent.config import Settings, get_settings
from triage_agent.schemas import AgentDecision, TraceStep
from triage_agent.state import TriageState


def confidence_check(state: TriageState, settings: Settings | None = None) -> dict:
    """Set `state.decision` from `state.draft.confidence` vs the confidence threshold.

    Doesn't downgrade a decision write_reply already made (e.g. CANNOT_ANSWER).
    """
    if state.decision == AgentDecision.CANNOT_ANSWER:
        return {}

    settings = settings or get_settings()
    assert state.draft is not None
    decision = (
        AgentDecision.READY_FOR_REVIEW
        if state.draft.confidence >= settings.confidence_threshold
        else AgentDecision.NEEDS_HUMAN_REVIEW
    )

    trace = TraceStep(node="confidence_check", summary=f"decision={decision.value}")
    return {
        "decision": decision,
        "trace": [*state.trace, trace],
        "step_count": state.step_count + 1,
    }
