"""Pydantic v2 models for every structured value passed through the agent graph."""

from enum import Enum

from pydantic import BaseModel, Field


class IssueCategory(str, Enum):
    BUG = "bug"
    FEATURE_REQUEST = "feature_request"
    QUESTION = "question"
    DOCUMENTATION = "documentation"
    OTHER = "other"


class Issue(BaseModel):
    """A GitHub issue as pulled from the REST API."""

    number: int
    title: str
    body: str
    author: str
    repo: str
    labels: list[str] = Field(default_factory=list)


class Classification(BaseModel):
    """Output of the classify node."""

    category: IssueCategory
    priority: int = Field(ge=1, le=5, description="1 = low, 5 = urgent")
    reasoning: str


class RetrievedDoc(BaseModel):
    """A single retrieved chunk from Chroma."""

    source: str
    content: str
    score: float = Field(ge=0.0, le=1.0)


class GradedResult(BaseModel):
    """Output of the grade node: whether retrieval was good enough."""

    docs: list[RetrievedDoc]
    is_sufficient: bool
    reason: str


class DraftReply(BaseModel):
    """Output of the write node: a grounded draft reply with its sources."""

    body: str
    sources: list[str]
    suggested_labels: list[str] = Field(default_factory=list)


class ConfidenceCheck(BaseModel):
    """Output of the confidence node."""

    score: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool


class ReviewDecision(BaseModel):
    """Human decision recorded after review."""

    approved: bool
    edited_body: str | None = None
    reviewer: str
