"""FastAPI webhook backend.

POST /webhook/github: verifies the GitHub webhook signature, then starts a
graph run for the issue (which pauses at human_review once a draft exists).
GET /drafts: lists runs currently paused, awaiting a human decision.
POST /drafts/{thread_id}/decision: submits a ReviewDecision and resumes the
run. Posting to GitHub happens only inside the graph's finalize node, and
only when the decision approves AND DRAFT_ONLY is false -- this module
never calls GitHubClient directly.
"""

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from langgraph.types import Command
from pydantic import BaseModel

from triage_agent.checkpoint import get_sqlite_checkpointer, make_thread_id
from triage_agent.config import Settings, get_settings
from triage_agent.graph import build_graph
from triage_agent.guardrails import GuardrailViolation
from triage_agent.logging_config import get_logger
from triage_agent.schemas import Issue, ReviewAction
from triage_agent.state import TriageState

logger = get_logger(__name__)

app = FastAPI(title="triage-agent")

_graph_cache: dict[str, Any] = {}


def get_graph(settings: Settings | None = None):
    """Build (once) and cache the graph, backed by the persistent SQLite checkpointer."""
    settings = settings or get_settings()
    if "graph" not in _graph_cache:
        _graph_cache["graph"] = build_graph(
            settings=settings, checkpointer=get_sqlite_checkpointer(settings)
        )
    return _graph_cache["graph"]


def reset_graph_cache() -> None:
    """Drop the cached graph, forcing the next get_graph() to rebuild it. For tests."""
    _graph_cache.clear()


def _load_pending(settings: Settings) -> dict[str, dict[str, Any]]:
    path = Path(settings.pending_drafts_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_pending(settings: Settings, pending: dict[str, dict[str, Any]]) -> None:
    path = Path(settings.pending_drafts_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pending), encoding="utf-8")


def verify_github_signature(payload_body: bytes, signature_header: str | None, secret: str) -> None:
    """Verify GitHub's X-Hub-Signature-256 HMAC header. Raises HTTPException on failure."""
    if not secret:
        raise HTTPException(status_code=500, detail="GITHUB_WEBHOOK_SECRET is not configured")
    if not signature_header or not signature_header.startswith("sha256="):
        raise HTTPException(status_code=401, detail="Missing or malformed signature")
    expected = (
        "sha256=" + hmac.new(secret.encode("utf-8"), payload_body, hashlib.sha256).hexdigest()
    )
    if not hmac.compare_digest(expected, signature_header):
        raise HTTPException(status_code=401, detail="Signature mismatch")


def _issue_from_webhook_payload(payload: dict[str, Any], repo: str) -> Issue:
    data = payload["issue"]
    return Issue(
        number=data["number"],
        title=data.get("title") or "",
        body=data.get("body") or "",
        author=(data.get("user") or {}).get("login", "unknown"),
        repo=repo,
        labels=[label["name"] for label in data.get("labels", [])],
        state=data.get("state", "open"),
        url=data.get("html_url", ""),
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.post("/webhook/github")
async def github_webhook(
    request: Request, x_hub_signature_256: str | None = Header(default=None)
) -> dict[str, Any]:
    """Receive a GitHub issue webhook and start a triage run for it."""
    settings = get_settings()
    body = await request.body()
    verify_github_signature(body, x_hub_signature_256, settings.github_webhook_secret)

    payload = json.loads(body)
    if payload.get("action") not in {"opened", "reopened"}:
        return {"status": "ignored", "reason": f"action={payload.get('action')}"}

    repo = payload.get("repository", {}).get("full_name") or settings.github_repo
    issue = _issue_from_webhook_payload(payload, repo)
    thread_id = make_thread_id(repo, issue.number)

    graph = get_graph(settings)
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state = graph.invoke(TriageState(issue=issue), config=config)
    except GuardrailViolation as exc:
        logger.warning(
            "guardrail blocked issue", extra={"thread_id": thread_id, "reason": str(exc)}
        )
        return {"status": "blocked", "reason": str(exc)}

    pending = _load_pending(settings)
    pending[thread_id] = {"repo": repo, "issue_number": issue.number, "title": issue.title}
    _save_pending(settings, pending)

    paused = "__interrupt__" in state
    logger.info("webhook started run", extra={"thread_id": thread_id, "paused": paused})
    return {"status": "pending_review" if paused else "done", "thread_id": thread_id}


@app.get("/drafts")
def list_drafts() -> list[dict[str, Any]]:
    """List runs currently paused at human_review, with their draft for display."""
    settings = get_settings()
    graph = get_graph(settings)
    pending = _load_pending(settings)

    drafts = []
    for thread_id, meta in pending.items():
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.next:
            continue  # already resumed past human_review
        values = snapshot.values
        classification = values.get("classification")
        draft = values.get("draft")
        decision = values.get("decision")
        drafts.append(
            {
                "thread_id": thread_id,
                **meta,
                "classification": classification.model_dump() if classification else None,
                "draft": draft.model_dump() if draft else None,
                "agent_decision": decision.value if decision else None,
            }
        )
    return drafts


class DecisionRequest(BaseModel):
    """Body for POST /drafts/{thread_id}/decision."""

    action: ReviewAction
    reviewer: str
    edited_markdown: str | None = None


@app.post("/drafts/{thread_id}/decision")
def submit_decision(thread_id: str, decision: DecisionRequest) -> dict[str, Any]:
    """Submit a human ReviewDecision, resuming the paused run."""
    settings = get_settings()
    graph = get_graph(settings)
    config = {"configurable": {"thread_id": thread_id}}

    snapshot = graph.get_state(config)
    if not snapshot.next:
        raise HTTPException(status_code=404, detail="No pending review for this thread_id")

    state = graph.invoke(Command(resume=decision.model_dump()), config=config)

    pending = _load_pending(settings)
    pending.pop(thread_id, None)
    _save_pending(settings, pending)

    logger.info(
        "review decision submitted",
        extra={
            "thread_id": thread_id,
            "action": decision.action.value,
            "reviewer": decision.reviewer,
        },
    )
    return {
        "thread_id": thread_id,
        "review_action": state["review"].action.value,
        "post_result": state["trace"][-1].summary,
    }
