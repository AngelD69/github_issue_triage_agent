"""Guardrail node: block list + daily cost cap, truncates oversized issue text.

Runs first, before any LLM call, so a disallowed or over-budget run is
refused cheaply -- no tokens spent. Raises GuardrailViolation to halt the
run; callers (the API, the CLI) are expected to catch it.
"""

from triage_agent.config import Settings, get_settings
from triage_agent.guardrails import check_issue_guardrails, truncate_issue_text
from triage_agent.schemas import TraceStep
from triage_agent.state import TriageState


def guard_issue(state: TriageState, settings: Settings | None = None) -> dict:
    """Validate `state.issue` against the block list/cost cap and cap its size."""
    settings = settings or get_settings()
    check_issue_guardrails(state.issue.title, state.issue.body, settings=settings)

    body, truncated = truncate_issue_text(state.issue.body, settings.max_issue_chars)
    issue = state.issue.model_copy(update={"body": body}) if truncated else state.issue

    summary = "ok" if not truncated else f"truncated to {settings.max_issue_chars} chars"
    trace = TraceStep(node="guard_issue", summary=summary)
    return {"issue": issue, "trace": [*state.trace, trace], "step_count": state.step_count + 1}
