"""Pydantic models for the evaluation harness (not used by the production graph)."""

from pydantic import BaseModel, Field

from triage_agent.schemas import IssueCategory


class EvalCase(BaseModel):
    """One evaluation case built from a closed GitHub issue."""

    repo: str
    issue_number: int
    title: str
    body: str
    labels: list[str] = Field(default_factory=list)
    true_category: IssueCategory
    is_duplicate: bool
    duplicate_of: int | None = None
    accepted_answer: str | None = None
    source_url: str


class BaselineOutput(BaseModel):
    """One LLM call, no retrieval, no graph: classify + draft + duplicate guess."""

    category: IssueCategory
    confidence: float = Field(ge=0.0, le=1.0)
    short_reason: str
    is_duplicate: bool
    duplicate_reason: str
    answer_markdown: str


class GroundednessJudgement(BaseModel):
    """LLM-as-judge verdict: is every claim in a reply supported by given chunks?"""

    is_grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)
