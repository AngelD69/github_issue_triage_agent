"""Grade node: decide whether retrieved chunks are good enough to write a reply from."""

from triage_agent.config import Settings, get_settings
from triage_agent.llm import call_structured, get_client
from triage_agent.schemas import RetrievalGrade, TraceStep
from triage_agent.state import TriageState

_PROMPT_TEMPLATE = """A user asked a question (derived from a GitHub issue) and these
chunks were retrieved from the project's docs. Decide whether they are sufficient to
write a grounded, accurate reply. If not, suggest a better search query.

Respond with JSON matching this schema:
{{"is_sufficient": boolean, "reason": string, "suggested_query": string or null}}

Query: {query}

Retrieved chunks:
{chunks}
"""


def _format_chunks(state: TriageState) -> str:
    if not state.retrieved_chunks:
        return "(none retrieved)"
    return "\n\n".join(f"[{i + 1}] {chunk.text}" for i, chunk in enumerate(state.retrieved_chunks))


def grade_results(state: TriageState, settings: Settings | None = None) -> dict:
    """Grade `state.retrieved_chunks` against `state.query`."""
    settings = settings or get_settings()
    client = get_client(settings)

    prompt = _PROMPT_TEMPLATE.format(query=state.query, chunks=_format_chunks(state))
    grade = call_structured(
        client=client,
        model=settings.groq_model,
        prompt=prompt,
        response_model=RetrievalGrade,
        settings=settings,
    )

    trace = TraceStep(
        node="grade_results",
        summary=f"is_sufficient={grade.is_sufficient} reason={grade.reason!r}",
    )
    return {
        "grade": grade,
        "trace": [*state.trace, trace],
        "step_count": state.step_count + 1,
    }
