"""Write node: draft a grounded reply citing retrieved sources.

Stub for Phase 0: returns a placeholder draft with no sources.
"""

from triage_agent.schemas import DraftReply
from triage_agent.state import TriageState


def write(state: TriageState) -> dict:
    """Draft a reply for `state.issue` grounded in `state.retrieval.docs`."""
    sources = [doc.source for doc in (state.retrieval.docs if state.retrieval else [])]
    draft = DraftReply(
        body="stub: draft reply not yet implemented",
        sources=sources,
    )
    return {"draft": draft}
