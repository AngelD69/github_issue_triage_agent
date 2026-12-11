from unittest.mock import patch

from triage_agent.config import Settings
from triage_agent.graph import build_graph
from triage_agent.schemas import (
    AgentDecision,
    DraftReply,
    IssueCategory,
    IssueClassification,
    RetrievalGrade,
    RetrievedChunk,
)
from triage_agent.state import TriageState

_CLASSIFICATION = IssueClassification(category=IssueCategory.BUG, confidence=0.8, short_reason="x")
_CHUNKS = [RetrievedChunk(text="relevant text", source_url="https://x/doc", score=0.9)]
_DRAFT = DraftReply(answer_markdown="here is the answer", confidence=0.9)


def _settings(**overrides) -> Settings:
    defaults = {"max_search_retries": 2, "max_steps_per_issue": 20, "confidence_threshold": 0.7}
    return Settings(**{**defaults, **overrides})


def test_graph_runs_end_to_end_when_retrieval_is_immediately_sufficient(sample_issue, tmp_path):
    sufficient_grade = RetrievalGrade(is_sufficient=True, reason="good enough")

    with (
        patch("triage_agent.nodes.classify.call_structured", return_value=_CLASSIFICATION),
        patch(
            "triage_agent.nodes.search_docs.rag_search_docs", return_value=_CHUNKS
        ) as search_mock,
        patch("triage_agent.nodes.grade_results.call_structured", return_value=sufficient_grade),
        patch("triage_agent.nodes.write_reply.call_structured", return_value=_DRAFT),
        patch("triage_agent.nodes.finalize._DEFAULT_LOG_PATH", tmp_path / "runs.jsonl"),
    ):
        graph = build_graph(settings=_settings())
        final_state = graph.invoke(TriageState(issue=sample_issue))

    assert search_mock.call_count == 1
    assert final_state["retry_count"] == 0
    assert final_state["draft"].cited_sources == ["https://x/doc"]
    assert final_state["decision"] == AgentDecision.READY_FOR_REVIEW


def test_graph_retry_loop_stops_at_max_search_retries(sample_issue, tmp_path):
    insufficient_grade = RetrievalGrade(is_sufficient=False, reason="weak", suggested_query="q2")

    with (
        patch("triage_agent.nodes.classify.call_structured", return_value=_CLASSIFICATION),
        patch(
            "triage_agent.nodes.search_docs.rag_search_docs", return_value=_CHUNKS
        ) as search_mock,
        patch("triage_agent.nodes.grade_results.call_structured", return_value=insufficient_grade),
        patch("triage_agent.nodes.write_reply.call_structured", return_value=_DRAFT),
        patch("triage_agent.nodes.finalize._DEFAULT_LOG_PATH", tmp_path / "runs.jsonl"),
    ):
        graph = build_graph(settings=_settings(max_search_retries=2))
        final_state = graph.invoke(TriageState(issue=sample_issue))

    # initial search + 2 retries = 3 calls to search_docs
    assert search_mock.call_count == 3
    assert final_state["retry_count"] == 2
    assert final_state["draft"] is not None  # still reaches write_reply eventually


def test_graph_flags_cannot_answer_when_nothing_relevant_found(sample_issue, tmp_path):
    insufficient_grade = RetrievalGrade(is_sufficient=False, reason="nothing found")

    with (
        patch("triage_agent.nodes.classify.call_structured", return_value=_CLASSIFICATION),
        patch("triage_agent.nodes.search_docs.rag_search_docs", return_value=[]),
        patch("triage_agent.nodes.grade_results.call_structured", return_value=insufficient_grade),
        patch("triage_agent.nodes.finalize._DEFAULT_LOG_PATH", tmp_path / "runs.jsonl"),
    ):
        graph = build_graph(settings=_settings(max_search_retries=1))
        final_state = graph.invoke(TriageState(issue=sample_issue))

    assert final_state["decision"] == AgentDecision.CANNOT_ANSWER
    assert final_state["draft"].cited_sources == []
