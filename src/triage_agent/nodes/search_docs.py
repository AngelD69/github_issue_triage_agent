"""Search node: query the doc index for chunks relevant to the current query."""

from triage_agent.config import Settings, get_settings
from triage_agent.rag import search_docs as rag_search_docs
from triage_agent.schemas import TraceStep
from triage_agent.state import TriageState


def search_docs(state: TriageState, settings: Settings | None = None) -> dict:
    """Search docs for `state.query` (falling back to the issue title on the first pass)."""
    settings = settings or get_settings()
    query = state.query or state.issue.title

    chunks = rag_search_docs(query, k=5, settings=settings)

    trace = TraceStep(node="search_docs", summary=f"query={query!r} -> {len(chunks)} chunk(s)")
    return {
        "query": query,
        "retrieved_chunks": chunks,
        "trace": [*state.trace, trace],
        "step_count": state.step_count + 1,
    }
