from unittest.mock import MagicMock, patch

from eval.langfuse_push import push_eval_results
from eval.schemas import EvalCase

from triage_agent.config import Settings
from triage_agent.schemas import IssueCategory


def _case(issue_number=1, true_category=IssueCategory.BUG, is_duplicate=False) -> EvalCase:
    return EvalCase(
        repo="o/r",
        issue_number=issue_number,
        title="t",
        body="b",
        true_category=true_category,
        is_duplicate=is_duplicate,
        source_url="https://x",
    )


def test_push_eval_results_is_noop_without_keys():
    settings = Settings(langfuse_public_key="", langfuse_secret_key="")
    cases = [_case()]
    per_case = [
        {
            "predicted_category": "bug",
            "true_category": "bug",
            "cost_usd": 0.0,
            "latency_seconds": 1.0,
        }
    ]

    with patch("eval.langfuse_push.get_langfuse_client", return_value=None) as get_client_mock:
        push_eval_results(cases, per_case, split="dev", mode="agent", settings=settings)

    get_client_mock.assert_called_once()


def test_push_eval_results_creates_dataset_and_scores_when_configured():
    settings = Settings(langfuse_public_key="pk", langfuse_secret_key="sk")
    cases = [_case(issue_number=42, true_category=IssueCategory.BUG)]
    per_case = [
        {
            "predicted_category": "bug",
            "true_category": "bug",
            "is_grounded": True,
            "retrieval_hit": False,
            "cost_usd": 0.01,
            "latency_seconds": 2.5,
            "trace_id": "trace-123",
        }
    ]

    client_mock = MagicMock()
    with patch("eval.langfuse_push.get_langfuse_client", return_value=client_mock):
        push_eval_results(cases, per_case, split="dev", mode="agent", settings=settings)

    client_mock.get_dataset.assert_called_once_with("triage-dev")
    client_mock.create_dataset_item.assert_called_once()
    assert client_mock.create_dataset_item.call_args.kwargs["dataset_name"] == "triage-dev"

    score_names = [c.kwargs["name"] for c in client_mock.create_score.call_args_list]
    assert "classification_correct" in score_names
    assert "groundedness" in score_names
    assert "retrieval_hit" in score_names
    assert "cost_usd" in score_names
    assert "latency_seconds" in score_names
    for call in client_mock.create_score.call_args_list:
        assert call.kwargs["trace_id"] == "trace-123"

    client_mock.flush.assert_called_once()


def test_push_eval_results_creates_dataset_when_missing():
    from langfuse.api.commons.errors.not_found_error import NotFoundError

    settings = Settings(langfuse_public_key="pk", langfuse_secret_key="sk")
    cases = [_case()]
    per_case = [
        {
            "predicted_category": "bug",
            "true_category": "bug",
            "cost_usd": 0.0,
            "latency_seconds": 1.0,
        }
    ]

    client_mock = MagicMock()
    client_mock.get_dataset.side_effect = NotFoundError(body="not found")
    with patch("eval.langfuse_push.get_langfuse_client", return_value=client_mock):
        push_eval_results(cases, per_case, split="dev", mode="baseline", settings=settings)

    client_mock.create_dataset.assert_called_once()
