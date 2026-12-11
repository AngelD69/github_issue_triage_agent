"""CLI entry point: run the triage graph on one real GitHub issue.

DRAFT_ONLY mode: this only prints the draft and trace. It never posts a
comment or labels on its own -- that requires explicit human approval via
GitHubClient.post_comment(..., approved=True) / add_labels(..., approved=True),
called from outside this module.

Run with:
    python -m triage_agent.run --issue-url https://github.com/owner/repo/issues/123
"""

import argparse
import re
import sys

from triage_agent.config import get_settings
from triage_agent.github_client import GitHubClient
from triage_agent.graph import build_graph
from triage_agent.schemas import Issue
from triage_agent.state import TriageState

_ISSUE_URL_RE = re.compile(r"github\.com/([^/]+/[^/]+)/issues/(\d+)")


def parse_issue_url(url: str) -> tuple[str, int]:
    """Extract (owner/repo, issue_number) from a GitHub issue URL."""
    match = _ISSUE_URL_RE.search(url)
    if not match:
        raise ValueError(f"Not a GitHub issue URL: {url}")
    return match.group(1), int(match.group(2))


def issue_from_github_json(data: dict, repo: str) -> Issue:
    """Build our Issue schema from a raw GitHub REST API issue payload."""
    return Issue(
        number=data["number"],
        title=data["title"],
        body=data.get("body") or "",
        author=(data.get("user") or {}).get("login", "unknown"),
        repo=repo,
        labels=[label["name"] for label in data.get("labels", [])],
        state=data.get("state", "open"),
        url=data.get("html_url", ""),
    )


def _print_trace(state: dict) -> None:
    print("\n--- trace ---")
    for step in state["trace"]:
        print(f"[{step.node}] {step.summary}")


def _print_result(state: dict) -> None:
    draft = state["draft"]
    decision = state["decision"]

    print("\n--- classification ---")
    classification = state["classification"]
    print(f"category={classification.category.value} confidence={classification.confidence:.2f}")
    print(f"reason: {classification.short_reason}")

    print("\n--- draft reply ---")
    print(draft.answer_markdown)

    print("\n--- sources ---")
    if draft.cited_sources:
        for url in draft.cited_sources:
            print(f"- {url}")
    else:
        print("(none)")

    print(f"\ndecision: {decision.value if decision else 'unknown'}")
    print(f"draft confidence: {draft.confidence:.2f}")
    print(f"retries used: {state['retry_count']}, steps used: {state['step_count']}")
    print("\n(DRAFT_ONLY mode: nothing was posted to GitHub.)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue-url", required=True, help="e.g. https://github.com/o/r/issues/1")
    args = parser.parse_args()

    # Some consoles (e.g. Windows cp1252) can't encode every character an
    # LLM might produce; fall back to replacing rather than crashing.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    repo, issue_number = parse_issue_url(args.issue_url)

    settings = get_settings()
    client = GitHubClient(settings=settings)
    raw_issue = client.fetch_issue(repo, issue_number)
    issue = issue_from_github_json(raw_issue, repo)

    graph = build_graph(settings=settings)
    final_state = graph.invoke(TriageState(issue=issue))

    _print_trace(final_state)
    _print_result(final_state)


if __name__ == "__main__":
    main()
