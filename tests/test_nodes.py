import json
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from triage_agent.config import Settings
from triage_agent.guardrails import GuardrailViolation
from triage_agent.nodes.classify import classify
from triage_agent.nodes.confidence_check import confidence_check
from triage_agent.nodes.finalize import finalize
from triage_agent.nodes.grade_results import grade_results
from triage_agent.nodes.guard_issue import guard_issue
from triage_agent.nodes.human_review import human_review
from triage_agent.nodes.rewrite_query import rewrite_query
from triage_agent.nodes.search_docs import search_docs
from triage_agent.nodes.write_reply import write_reply
from triage_agent.schemas import (
    AgentDecision,
    DraftReply,
    IssueCategory,
    IssueClassification,
    RetrievalGrade,
    RetrievedChunk,
    ReviewAction,
)
from triage_agent.state import TriageState


def _guard_settings(tmp_path, **overrides) -> Settings:
    defaults = {
        "block_list_terms": "",
        "max_issue_chars": 20_000,
        "daily_cost_cap_usd": 5.0,
        "cost_log_path": str(tmp_path / "cost_log.jsonl"),
    }
    return Settings(**{**defaults, **overrides})


def test_guard_issue_passes_clean_issue(sample_state: TriageState, tmp_path):
    result = guard_issue(sample_state, settings=_guard_settings(tmp_path))

    assert result["issue"].body == sample_state.issue.body
    assert result["step_count"] == 1
    assert result["trace"][-1].summary == "ok"


def test_guard_issue_truncates_long_body(sample_state: TriageState, tmp_path):
    state = sample_state.model_copy(
        update={"issue": sample_state.issue.model_copy(update={"body": "x" * 100})}
    )
    settings = _guard_settings(tmp_path, max_issue_chars=10)

    result = guard_issue(state, settings=settings)

    assert len(result["issue"].body) > 10  # includes the truncation notice
    assert result["issue"].body.startswith("x" * 10)
    assert "truncated" in result["trace"][-1].summary


def test_guard_issue_blocks_on_block_list_terms(sample_state: TriageState, tmp_path):
    settings = _guard_settings(tmp_path, block_list_terms="secret-token")
    state = sample_state.model_copy(
        update={
            "issue": sample_state.issue.model_copy(
                update={"body": "here is a secret-token for you"}
            )
        }
    )

    with pytest.raises(GuardrailViolation):
        guard_issue(state, settings=settings)


def test_guard_issue_blocks_when_daily_cost_cap_already_hit(sample_state: TriageState, tmp_path):
    settings = _guard_settings(tmp_path, daily_cost_cap_usd=1.0)
    cost_log = tmp_path / "cost_log.jsonl"
    cost_log.parent.mkdir(parents=True, exist_ok=True)
    cost_log.write_text(
        json.dumps({"date": datetime.now(UTC).date().isoformat(), "cost_usd": 1.5}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(GuardrailViolation):
        guard_issue(sample_state, settings=settings)


def test_human_review_validates_resume_payload(sample_state: TriageState):
    state = sample_state.model_copy(
        update={"draft": DraftReply(answer_markdown="x", confidence=0.9)}
    )
    with patch(
        "triage_agent.nodes.human_review.interrupt",
        return_value={"action": "approve", "reviewer": "bob"},
    ):
        result = human_review(state)

    assert result["review"].action == ReviewAction.APPROVE
    assert result["review"].reviewer == "bob"
    assert result["review"].approved is True


def test_classify_sets_classification(sample_state: TriageState):
    fake_result = IssueClassification(category=IssueCategory.BUG, confidence=0.8, short_reason="x")
    with patch("triage_agent.nodes.classify.call_structured", return_value=fake_result):
        result = classify(sample_state)

    assert result["classification"] is fake_result
    assert result["step_count"] == 1
    assert result["trace"][-1].node == "classify"


def test_search_docs_falls_back_to_issue_title(sample_state: TriageState):
    chunks = [RetrievedChunk(text="t", source_url="https://x", score=0.9)]
    with patch("triage_agent.nodes.search_docs.rag_search_docs", return_value=chunks) as mocked:
        result = search_docs(sample_state)

    mocked.assert_called_once()
    assert mocked.call_args.args[0] == sample_state.issue.title
    assert result["query"] == sample_state.issue.title
    assert result["retrieved_chunks"] == chunks


def test_grade_results_sets_grade(sample_state: TriageState):
    fake_grade = RetrievalGrade(is_sufficient=False, reason="weak", suggested_query="better query")
    with patch("triage_agent.nodes.grade_results.call_structured", return_value=fake_grade):
        result = grade_results(sample_state)

    assert result["grade"] is fake_grade
    assert result["step_count"] == 1


def test_rewrite_query_uses_suggested_query_and_bumps_retry_count(sample_state: TriageState):
    state = sample_state.model_copy(
        update={"grade": RetrievalGrade(is_sufficient=False, reason="x", suggested_query="new q")}
    )

    result = rewrite_query(state)

    assert result["query"] == "new q"
    assert result["retry_count"] == 1


def test_rewrite_query_falls_back_to_old_query_when_no_suggestion(sample_state: TriageState):
    state = sample_state.model_copy(
        update={"query": "old q", "grade": RetrievalGrade(is_sufficient=False, reason="x")}
    )

    result = rewrite_query(state)

    assert result["query"] == "old q"


def test_write_reply_returns_cannot_answer_when_no_chunks(sample_state: TriageState):
    result = write_reply(sample_state)

    assert result["decision"] == AgentDecision.CANNOT_ANSWER
    assert result["draft"].confidence == 0.0
    assert result["draft"].cited_sources == []


def test_write_reply_fills_cited_sources_from_chunks_not_llm(sample_state: TriageState):
    chunks = [
        RetrievedChunk(text="a", source_url="https://x/1", score=0.9),
        RetrievedChunk(text="b", source_url="https://x/2", score=0.8),
    ]
    state = sample_state.model_copy(update={"retrieved_chunks": chunks})
    llm_draft = DraftReply(
        answer_markdown="reply text",
        cited_sources=["https://hallucinated-url"],  # should be overwritten
        confidence=0.6,
    )

    with patch("triage_agent.nodes.write_reply.call_structured", return_value=llm_draft):
        result = write_reply(state)

    assert result["draft"].cited_sources == ["https://x/1", "https://x/2"]
    assert "decision" not in result  # write_reply doesn't set decision when chunks exist


def test_confidence_check_ready_when_above_threshold(sample_state: TriageState):
    state = sample_state.model_copy(
        update={"draft": DraftReply(answer_markdown="x", confidence=0.9)}
    )
    settings = MagicMock(confidence_threshold=0.7)

    result = confidence_check(state, settings=settings)

    assert result["decision"] == AgentDecision.READY_FOR_REVIEW


def test_confidence_check_needs_review_when_below_threshold(sample_state: TriageState):
    state = sample_state.model_copy(
        update={"draft": DraftReply(answer_markdown="x", confidence=0.3)}
    )
    settings = MagicMock(confidence_threshold=0.7)

    result = confidence_check(state, settings=settings)

    assert result["decision"] == AgentDecision.NEEDS_HUMAN_REVIEW


def test_confidence_check_does_not_downgrade_cannot_answer(sample_state: TriageState):
    state = sample_state.model_copy(
        update={
            "draft": DraftReply(answer_markdown="x", confidence=0.9),
            "decision": AgentDecision.CANNOT_ANSWER,
        }
    )

    result = confidence_check(state)

    assert result == {}


def test_finalize_writes_log_line(sample_state: TriageState, tmp_path):
    log_path = tmp_path / "runs.jsonl"
    state = sample_state.model_copy(
        update={"draft": DraftReply(answer_markdown="x", confidence=0.5)}
    )

    result = finalize(state, log_path=log_path)

    assert log_path.exists()
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1
    assert result["trace"][-1].node == "finalize"
