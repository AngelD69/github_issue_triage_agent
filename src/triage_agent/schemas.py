"""Pydantic v2 models for every structured value passed through the agent graph."""

from enum import Enum

from pydantic import BaseModel, Field


class IssueCategory(str, Enum):
    BUG = "bug"
    QUESTION = "question"
    FEATURE = "feature"
    DUPLICATE = "duplicate"
    OTHER = "other"


class Issue(BaseModel):
    """A GitHub issue as pulled from the REST API."""

    number: int
    title: str
    body: str
    author: str
    repo: str
    labels: list[str] = Field(default_factory=list)
    state: str = "open"
    url: str = ""


class IssueClassification(BaseModel):
    """Output of the classify node."""

    category: IssueCategory
    confidence: float = Field(ge=0.0, le=1.0)
    short_reason: str


class DocChunk(BaseModel):
    """A chunk of a doc/issue produced at index-build time, before embedding."""

    text: str
    file_path: str
    heading: str
    url: str


class RetrievedChunk(BaseModel):
    """A single retrieved chunk from Chroma, with its similarity score."""

    text: str
    source_url: str
    score: float = Field(ge=0.0, le=1.0)


class RetrievalGrade(BaseModel):
    """Output of the grade node: whether retrieval was good enough."""

    is_sufficient: bool
    reason: str
    suggested_query: str | None = None


class DraftReply(BaseModel):
    """Output of the write node: a grounded draft reply with its sources."""

    answer_markdown: str
    cited_sources: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    suggested_labels: list[str] = Field(default_factory=list)


class AgentDecision(str, Enum):
    """What the graph itself concluded about a draft, before human review."""

    READY_FOR_REVIEW = "ready_for_review"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    CANNOT_ANSWER = "cannot_answer"


class TraceStep(BaseModel):
    """One node's contribution to a run, for printing/debugging the graph."""

    node: str
    summary: str


class ReviewAction(str, Enum):
    """What a human reviewer decided to do with a draft."""

    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"


class ReviewDecision(BaseModel):
    """Human decision recorded after review."""

    action: ReviewAction
    edited_markdown: str | None = None
    reviewer: str

    @property
    def approved(self) -> bool:
        """True if this decision clears the draft (as-is or edited) for posting."""
        return self.action in (ReviewAction.APPROVE, ReviewAction.EDIT)


class AgentResult(BaseModel):
    """Final logged record for one issue run through the pipeline."""

    issue: Issue
    classification: IssueClassification
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    draft: DraftReply
    review: ReviewDecision | None = None
