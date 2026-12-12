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
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from langgraph.types import Command
from pydantic import BaseModel

from triage_agent.checkpoint import get_sqlite_checkpointer, make_thread_id
from triage_agent.config import Settings, get_settings
from triage_agent.graph import build_graph
from triage_agent.guardrails import GuardrailViolation
from triage_agent.llm import MissingAPIKeyError
from triage_agent.logging_config import get_logger
from triage_agent.observability import traced_run
from triage_agent.schemas import Issue, ReviewAction
from triage_agent.state import TriageState

logger = get_logger(__name__)

_graph_cache: dict[str, Any] = {}

# "not_started" | "building" | "ready" | "skipped" | "failed: <reason>" --
# reported on /health so a cold start's progress (or failure) is visible
# without digging through logs. Index building must never block uvicorn
# from binding its port: Render's health check fails the deploy otherwise.
_index_build_status = "not_started"


def _build_index_in_background(settings: Settings) -> None:
    global _index_build_status
    if not settings.github_repo:
        _index_build_status = "skipped: GITHUB_REPO not set"
        return
    if Path(settings.chroma_persist_dir).exists():
        _index_build_status = "skipped: index already present"
        return

    _index_build_status = "building"
    try:
        from triage_agent.github_client import GitHubClient, GitHubError
        from triage_agent.rag import build_index

        data_dir = Path("data")
        data_dir.mkdir(parents=True, exist_ok=True)
        client = GitHubClient(settings=settings)
        try:
            issues = client.fetch_issues(settings.github_repo, state="all", max_issues=100)
            docs = client.fetch_docs(settings.github_repo)
        except GitHubError as exc:
            _index_build_status = f"failed: GitHub fetch error: {exc}"
            return
        (data_dir / "issues.json").write_text(json.dumps(issues), encoding="utf-8")
        (data_dir / "docs.json").write_text(json.dumps(docs), encoding="utf-8")

        build_index(data_dir=data_dir, settings=settings)
        _index_build_status = "ready"
    except Exception as exc:  # noqa: BLE001 -- a background thread must not crash the process
        logger.error("background index build failed", extra={"error": str(exc)})
        _index_build_status = f"failed: {exc}"


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Kick off the index build off the request-serving thread, after the
    port is already bound -- never block startup on a slow GitHub
    fetch/embedding pass (that's what caused Render's health check to see
    "no open ports" during a cold start before this existed)."""
    settings = get_settings()
    threading.Thread(target=_build_index_in_background, args=(settings,), daemon=True).start()
    yield


app = FastAPI(title="triage-agent", lifespan=_lifespan)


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


def require_reviewer_key(settings: Settings, x_reviewer_key: str | None) -> None:
    """Guard /drafts* with a shared secret, since thread_ids are predictable
    (`repo--issue-N`) and these endpoints read/submit real review decisions.

    If REVIEWER_API_KEY isn't set, this is a no-op (keeps local dev/tests
    friction-free) -- but DEPLOY.md calls out that any public deployment
    must set it, since an unauthenticated caller could otherwise list every
    pending draft or fake an approve/edit/reject for any issue it can guess.
    """
    if not settings.reviewer_api_key:
        return
    if not x_reviewer_key or not hmac.compare_digest(x_reviewer_key, settings.reviewer_api_key):
        raise HTTPException(status_code=401, detail="Missing or invalid X-Reviewer-Key")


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
def health() -> dict[str, Any]:
    """Liveness check, plus a config summary so a cold-started deploy can be
    diagnosed from this endpoint alone (never returns secret values, only
    whether each is set)."""
    settings = get_settings()
    return {
        "status": "ok",
        "draft_only": settings.draft_only,
        "groq_api_key_set": bool(settings.groq_api_key),
        "github_token_set": bool(settings.github_token),
        "github_webhook_secret_set": bool(settings.github_webhook_secret),
        "reviewer_api_key_set": bool(settings.reviewer_api_key),
        "github_repo": settings.github_repo or None,
        "index_build_status": _index_build_status,
    }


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
        with traced_run(settings, repo=repo, issue_number=issue.number) as trace:
            state = graph.invoke(TriageState(issue=issue), config=config)
            if state.get("classification"):
                trace.add_tag(f"category-{state['classification'].category.value}")
    except GuardrailViolation as exc:
        logger.warning(
            "guardrail blocked issue", extra={"thread_id": thread_id, "reason": str(exc)}
        )
        return {"status": "blocked", "reason": str(exc)}
    except MissingAPIKeyError as exc:
        logger.error("missing API key", extra={"thread_id": thread_id, "reason": str(exc)})
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    pending = _load_pending(settings)
    pending[thread_id] = {"repo": repo, "issue_number": issue.number, "title": issue.title}
    _save_pending(settings, pending)

    paused = "__interrupt__" in state
    logger.info("webhook started run", extra={"thread_id": thread_id, "paused": paused})
    return {"status": "pending_review" if paused else "done", "thread_id": thread_id}


@app.get("/drafts")
def list_drafts(x_reviewer_key: str | None = Header(default=None)) -> list[dict[str, Any]]:
    """List runs currently paused at human_review, with their draft for display."""
    settings = get_settings()
    require_reviewer_key(settings, x_reviewer_key)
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
def submit_decision(
    thread_id: str,
    decision: DecisionRequest,
    x_reviewer_key: str | None = Header(default=None),
) -> dict[str, Any]:
    """Submit a human ReviewDecision, resuming the paused run."""
    settings = get_settings()
    require_reviewer_key(settings, x_reviewer_key)
    graph = get_graph(settings)
    config = {"configurable": {"thread_id": thread_id}}

    snapshot = graph.get_state(config)
    if not snapshot.next:
        raise HTTPException(status_code=404, detail="No pending review for this thread_id")

    issue = snapshot.values["issue"]
    with traced_run(settings, repo=issue.repo, issue_number=issue.number) as trace:
        state = graph.invoke(Command(resume=decision.model_dump()), config=config)
        trace.add_tag(f"review-{decision.action.value}")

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
