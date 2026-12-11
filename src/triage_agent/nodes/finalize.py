"""Finalize node: the graph's terminal node.

Posts to GitHub only when a human ReviewDecision approved the draft (via
the human_review interrupt upstream of this node) AND DRAFT_ONLY is false.
Either condition failing means: log only, never post. This is the one
place in the whole pipeline that is allowed to call post_comment/add_labels
with approved=True, and it only does so right after checking both
conditions itself -- it never just forwards a caller's claim.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from triage_agent.config import Settings, get_settings
from triage_agent.github_client import GitHubClient
from triage_agent.logging_config import get_logger
from triage_agent.schemas import ReviewAction, TraceStep
from triage_agent.state import TriageState

_DEFAULT_LOG_PATH = Path("data") / "agent_runs.jsonl"
_logger = get_logger(__name__)


def _maybe_post_to_github(
    state: TriageState, settings: Settings, github_client: GitHubClient | None
) -> str:
    """Post the approved/edited draft to GitHub if, and only if, allowed. Returns a summary."""
    if state.review is None or not state.review.approved:
        return "not posted (no approval)"
    if settings.draft_only:
        return "not posted (DRAFT_ONLY)"
    if state.draft is None:
        return "not posted (no draft)"

    client = github_client or GitHubClient(settings=settings)
    body = (
        state.review.edited_markdown
        if state.review.action == ReviewAction.EDIT and state.review.edited_markdown
        else state.draft.answer_markdown
    )
    client.post_comment(state.issue.repo, state.issue.number, body, approved=True)
    if state.draft.suggested_labels:
        client.add_labels(
            state.issue.repo, state.issue.number, state.draft.suggested_labels, approved=True
        )
    _logger.info(
        "posted to github",
        extra={
            "repo": state.issue.repo,
            "issue_number": state.issue.number,
            "reviewer": state.review.reviewer,
        },
    )
    return "posted"


def finalize(
    state: TriageState,
    settings: Settings | None = None,
    github_client: GitHubClient | None = None,
    log_path: Path | None = None,
) -> dict:
    """Post to GitHub if approved and allowed, then log the run."""
    settings = settings or get_settings()
    post_result = _maybe_post_to_github(state, settings, github_client)
    _logger.info(
        "finalize",
        extra={
            "repo": state.issue.repo,
            "issue_number": state.issue.number,
            "post_result": post_result,
        },
    )

    log_path = log_path or _DEFAULT_LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "issue_number": state.issue.number,
        "repo": state.issue.repo,
        "category": state.classification.category.value if state.classification else None,
        "decision": state.decision.value if state.decision else None,
        "review_action": state.review.action.value if state.review else None,
        "post_result": post_result,
        "confidence": state.draft.confidence if state.draft else None,
        "retry_count": state.retry_count,
        "step_count": state.step_count,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    trace = TraceStep(node="finalize", summary=f"{post_result}; logged to {log_path}")
    return {"trace": [*state.trace, trace], "step_count": state.step_count + 1}
