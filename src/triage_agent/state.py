"""The LangGraph state threaded through every node in the triage graph."""

from pydantic import BaseModel, Field

from triage_agent.schemas import (
    DraftReply,
    Issue,
    IssueClassification,
    RetrievalGrade,
    RetrievedChunk,
    ReviewDecision,
)


class TriageState(BaseModel):
    """Full state of one issue as it moves through the graph."""

    issue: Issue
    query: str = ""
    search_attempts: int = 0
    classification: IssueClassification | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    grade: RetrievalGrade | None = None
    draft: DraftReply | None = None
    needs_human_review: bool = True
    review: ReviewDecision | None = None
