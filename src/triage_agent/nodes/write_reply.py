"""Write node: draft a grounded reply citing only retrieved chunks.

If nothing relevant was retrieved (even after the search-retry loop), this
skips the LLM entirely and returns a deterministic "cannot answer, needs a
human" draft -- more reliable than trusting a prompt to self-restrain, and
it directly satisfies the "must only use retrieved chunks" requirement.
"""

from triage_agent.config import Settings, get_settings
from triage_agent.llm import call_structured, get_client
from triage_agent.schemas import AgentDecision, DraftReply, TraceStep
from triage_agent.state import TriageState

_PROMPT_TEMPLATE = """Write a reply to this GitHub issue, using ONLY the numbered
reference chunks below as your source of facts. Cite chunks inline as [1], [2], etc.
Do not state anything as fact that isn't supported by a chunk. If the chunks don't
fully answer the issue, say so plainly in the reply rather than guessing.

Respond with JSON matching this schema:
{{"answer_markdown": string, "cited_sources": [string, ...], "confidence": float 0-1,
 "suggested_labels": [string, ...]}}
(cited_sources will be overwritten with the real source URLs; it's fine to leave it empty.)

Issue title: {title}
Issue body: {body}

Reference chunks:
{chunks}
"""

_CANNOT_ANSWER_TEXT = (
    "I couldn't find anything in the project's docs that answers this issue "
    "confidently, so I'm not drafting a reply. Flagging this for a human to "
    "look at directly."
)


def _format_chunks(state: TriageState) -> str:
    return "\n\n".join(f"[{i + 1}] {chunk.text}" for i, chunk in enumerate(state.retrieved_chunks))


def write_reply(state: TriageState, settings: Settings | None = None) -> dict:
    """Draft a reply for `state.issue`, grounded only in `state.retrieved_chunks`."""
    if not state.retrieved_chunks:
        draft = DraftReply(
            answer_markdown=_CANNOT_ANSWER_TEXT,
            cited_sources=[],
            confidence=0.0,
            suggested_labels=["needs-human-input"],
        )
        trace = TraceStep(node="write_reply", summary="no retrieved chunks -> cannot answer")
        return {
            "draft": draft,
            "decision": AgentDecision.CANNOT_ANSWER,
            "trace": [*state.trace, trace],
            "step_count": state.step_count + 1,
        }

    settings = settings or get_settings()
    client = get_client(settings)

    prompt = _PROMPT_TEMPLATE.format(
        title=state.issue.title, body=state.issue.body, chunks=_format_chunks(state)
    )
    draft = call_structured(
        client=client,
        model=settings.groq_model,
        prompt=prompt,
        response_model=DraftReply,
    )

    source_urls = list(dict.fromkeys(chunk.source_url for chunk in state.retrieved_chunks))
    draft = draft.model_copy(update={"cited_sources": source_urls})

    trace = TraceStep(
        node="write_reply",
        summary=f"confidence={draft.confidence:.2f} sources={len(source_urls)}",
    )
    return {
        "draft": draft,
        "trace": [*state.trace, trace],
        "step_count": state.step_count + 1,
    }
