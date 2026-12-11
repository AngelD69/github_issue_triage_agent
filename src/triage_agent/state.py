"""The LangGraph state threaded through every node in the triage graph."""

from pydantic import BaseModel

from triage_agent.schemas import (
    Classification,
    ConfidenceCheck,
    DraftReply,
    GradedResult,
    Issue,
    ReviewDecision,
)


class TriageState(BaseModel):
    """Full state of one issue as it moves through the graph."""

    issue: Issue
    query: str = ""
    search_attempts: int = 0
    classification: Classification | None = None
    retrieval: GradedResult | None = None
    draft: DraftReply | None = None
    confidence: ConfidenceCheck | None = None
    review: ReviewDecision | None = None
