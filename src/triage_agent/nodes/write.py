"""Write node: draft a grounded reply citing retrieved sources.

Stub for Phase 0-1: returns a placeholder draft with no sources.
"""

from triage_agent.schemas import DraftReply
from triage_agent.state import TriageState


def write(state: TriageState) -> dict:
    """Draft a reply for `state.issue` grounded in `state.retrieved_chunks`."""
    sources = [chunk.source_url for chunk in state.retrieved_chunks]
    draft = DraftReply(
        answer_markdown="stub: draft reply not yet implemented",
        cited_sources=sources,
        confidence=0.0,
    )
    return {"draft": draft}
