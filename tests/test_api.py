import hashlib
import hmac
import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import triage_agent.api as api_module
from triage_agent.api import app
from triage_agent.config import Settings
from triage_agent.schemas import (
    DraftReply,
    IssueCategory,
    IssueClassification,
    RetrievalGrade,
    RetrievedChunk,
)

_SECRET = "test-webhook-secret"
_CLASSIFICATION = IssueClassification(category=IssueCategory.BUG, confidence=0.8, short_reason="x")
_CHUNKS = [RetrievedChunk(text="relevant text", source_url="https://x/doc", score=0.9)]
_GRADE = RetrievalGrade(is_sufficient=True, reason="good enough")
_DRAFT = DraftReply(answer_markdown="here is the answer", confidence=0.9)


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        github_webhook_secret=_SECRET,
        draft_only=False,
        checkpoint_db_path=str(tmp_path / "checkpoints.sqlite"),
        pending_drafts_path=str(tmp_path / "pending.json"),
        cost_log_path=str(tmp_path / "cost_log.jsonl"),
        block_list_terms="",
        daily_cost_cap_usd=5.0,
    )
    api_module.reset_graph_cache()
    with (
        patch("triage_agent.nodes.classify.call_structured", return_value=_CLASSIFICATION),
        patch("triage_agent.nodes.search_docs.rag_search_docs", return_value=_CHUNKS),
        patch("triage_agent.nodes.grade_results.call_structured", return_value=_GRADE),
        patch("triage_agent.nodes.write_reply.call_structured", return_value=_DRAFT),
        patch("triage_agent.api.get_settings", return_value=settings),
        patch("triage_agent.nodes.finalize.GitHubClient") as github_client_cls,
    ):
        yield TestClient(app), github_client_cls
    api_module.reset_graph_cache()


def _sign(body: bytes, secret: str = _SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _issue_payload(
    number: int = 42, title: str = "crash on start", body: str = "steps..."
) -> bytes:
    payload = {
        "action": "opened",
        "repository": {"full_name": "AngelD69/github_issue_triage_agent"},
        "issue": {
            "number": number,
            "title": title,
            "body": body,
            "user": {"login": "octocat"},
            "labels": [],
            "state": "open",
            "html_url": f"https://github.com/o/r/issues/{number}",
        },
    }
    return json.dumps(payload).encode()


def test_health(client):
    test_client, _ = client
    body = test_client.get("/health").json()
    assert body["status"] == "ok"
    assert "groq_api_key_set" in body
    assert "github_webhook_secret_set" in body


def test_webhook_rejects_bad_signature(client):
    test_client, _ = client
    body = _issue_payload()
    resp = test_client.post(
        "/webhook/github",
        content=body,
        headers={"X-Hub-Signature-256": "sha256=deadbeef"},
    )
    assert resp.status_code == 401


def test_webhook_rejects_missing_signature(client):
    test_client, _ = client
    resp = test_client.post("/webhook/github", content=_issue_payload())
    assert resp.status_code == 401


def test_webhook_to_draft_to_approval_flow(client):
    test_client, github_client_cls = client
    body = _issue_payload(number=101)

    resp = test_client.post(
        "/webhook/github", content=body, headers={"X-Hub-Signature-256": _sign(body)}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "pending_review"
    thread_id = data["thread_id"]

    drafts = test_client.get("/drafts").json()
    assert any(d["thread_id"] == thread_id for d in drafts)
    listed = next(d for d in drafts if d["thread_id"] == thread_id)
    assert listed["draft"]["answer_markdown"] == _DRAFT.answer_markdown

    decision_resp = test_client.post(
        f"/drafts/{thread_id}/decision",
        json={"action": "approve", "reviewer": "alice"},
    )
    assert decision_resp.status_code == 200
    assert decision_resp.json()["review_action"] == "approve"
    github_client_cls.return_value.post_comment.assert_called_once()

    # No longer pending after the decision.
    assert all(d["thread_id"] != thread_id for d in test_client.get("/drafts").json())


def test_drafts_require_reviewer_key_when_configured(tmp_path):
    settings = Settings(
        github_webhook_secret=_SECRET,
        reviewer_api_key="s3cret",
        draft_only=False,
        checkpoint_db_path=str(tmp_path / "checkpoints.sqlite"),
        pending_drafts_path=str(tmp_path / "pending.json"),
        cost_log_path=str(tmp_path / "cost_log.jsonl"),
        block_list_terms="",
        daily_cost_cap_usd=5.0,
    )
    api_module.reset_graph_cache()
    with patch("triage_agent.api.get_settings", return_value=settings):
        test_client = TestClient(app)

        no_key_resp = test_client.get("/drafts")
        assert no_key_resp.status_code == 401

        wrong_key_resp = test_client.get("/drafts", headers={"X-Reviewer-Key": "nope"})
        assert wrong_key_resp.status_code == 401

        ok_resp = test_client.get("/drafts", headers={"X-Reviewer-Key": "s3cret"})
        assert ok_resp.status_code == 200

        decision_resp = test_client.post(
            "/drafts/does-not-exist/decision",
            json={"action": "approve", "reviewer": "alice"},
        )
        assert decision_resp.status_code == 401
    api_module.reset_graph_cache()


def test_decision_on_unknown_thread_is_404(client):
    test_client, _ = client
    resp = test_client.post(
        "/drafts/does-not-exist/decision", json={"action": "approve", "reviewer": "alice"}
    )
    assert resp.status_code == 404


def test_webhook_ignores_non_opened_actions(client):
    test_client, _ = client
    payload = json.loads(_issue_payload())
    payload["action"] = "closed"
    body = json.dumps(payload).encode()

    resp = test_client.post(
        "/webhook/github", content=body, headers={"X-Hub-Signature-256": _sign(body)}
    )
    assert resp.json()["status"] == "ignored"


def test_webhook_blocked_by_guardrail_returns_blocked_status(tmp_path):
    settings = Settings(
        github_webhook_secret=_SECRET,
        draft_only=False,
        checkpoint_db_path=str(tmp_path / "checkpoints.sqlite"),
        pending_drafts_path=str(tmp_path / "pending.json"),
        cost_log_path=str(tmp_path / "cost_log.jsonl"),
        block_list_terms="secret-leak-term",
    )
    api_module.reset_graph_cache()
    body = _issue_payload(number=202, body="here is my secret-leak-term content")

    with patch("triage_agent.api.get_settings", return_value=settings):
        test_client = TestClient(app)
        resp = test_client.post(
            "/webhook/github", content=body, headers={"X-Hub-Signature-256": _sign(body)}
        )

    api_module.reset_graph_cache()
    assert resp.json()["status"] == "blocked"
