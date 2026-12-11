"""Search node: query Chroma for relevant docs/past issues.

Stub for Phase 0: returns no retrieved docs. Phase 1+ wires in the real Chroma
collection and embedding model.
"""

from triage_agent.state import TriageState


def search(state: TriageState) -> dict:
    """Search docs for `state.query` (or the issue title/body on first pass)."""
    query = state.query or state.issue.title
    return {"query": query}
