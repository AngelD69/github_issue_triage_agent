"""Review node: the graph's terminal node in DRAFT-ONLY mode.

The agent never posts to GitHub on its own. This node only records that the
issue is now sitting in the human review queue; the actual approve/edit/reject
decision is made outside the graph (e.g. via the Streamlit dashboard) and fed
back in as a ReviewDecision, not produced by the agent itself.
"""

from triage_agent.state import TriageState


def review(state: TriageState) -> dict:
    """Mark the draft as awaiting human review. No-op for Phase 0."""
    return {}
