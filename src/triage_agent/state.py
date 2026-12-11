"""The LangGraph state threaded through every node in the triage graph."""

from pydantic import BaseModel, Field

from triage_agent.schemas import (
    AgentDecision,
    DraftReply,
    Issue,
    IssueClassification,
    RetrievalGrade,
    RetrievedChunk,
    ReviewDecision,
    TraceStep,
)


class TriageState(BaseModel):
    """Full state of one issue as it moves through the graph."""

    issue: Issue
    classification: IssueClassification | None = None
    query: str = ""
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    grade: RetrievalGrade | None = None
    retry_count: int = 0
    draft: DraftReply | None = None
    decision: AgentDecision | None = None
    review: ReviewDecision | None = None
    trace: list[TraceStep] = Field(default_factory=list)
    step_count: int = 0
