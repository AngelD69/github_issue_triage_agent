"""CLI entry point: run the triage graph on one real GitHub issue.

The graph pauses at human_review after drafting a reply. This command
prints the trace/draft and, if paused, how to resume. Posting to GitHub
only ever happens from the finalize node, and only after an approve/edit
decision AND DRAFT_ONLY=false -- never from this CLI directly.

Run with:
    python -m triage_agent.run --issue-url https://github.com/owner/repo/issues/123
    python -m triage_agent.run --issue-url ... --decision approve --reviewer alice
"""

import argparse
import re
import sys

from langgraph.types import Command

from triage_agent.checkpoint import get_sqlite_checkpointer, make_thread_id
from triage_agent.config import get_settings
from triage_agent.github_client import GitHubClient
from triage_agent.graph import build_graph
from triage_agent.observability import traced_run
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue-url", required=True, help="e.g. https://github.com/o/r/issues/1")
    parser.add_argument("--decision", choices=["approve", "edit", "reject"], default=None)
    parser.add_argument("--reviewer", default=None, help="required with --decision")
    parser.add_argument("--edited-markdown", default=None, help="body to post when --decision edit")
    args = parser.parse_args()

    # Some consoles (e.g. Windows cp1252) can't encode every character an
    # LLM might produce; fall back to replacing rather than crashing.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    repo, issue_number = parse_issue_url(args.issue_url)
    settings = get_settings()
    thread_config = {"configurable": {"thread_id": make_thread_id(repo, issue_number)}}
    graph = build_graph(settings=settings, checkpointer=get_sqlite_checkpointer(settings))

    with traced_run(settings, repo=repo, issue_number=issue_number) as trace:
        if args.decision:
            if not args.reviewer:
                raise SystemExit("--reviewer is required with --decision")
            resume = {
                "action": args.decision,
                "reviewer": args.reviewer,
                "edited_markdown": args.edited_markdown,
            }
            final_state = graph.invoke(Command(resume=resume), config=thread_config)
        else:
            client = GitHubClient(settings=settings)
            raw_issue = client.fetch_issue(repo, issue_number)
            issue = issue_from_github_json(raw_issue, repo)
            final_state = graph.invoke(TriageState(issue=issue), config=thread_config)

        if final_state.get("classification"):
            trace.add_tag(f"category-{final_state['classification'].category.value}")

    _print_trace(final_state)
    _print_result(final_state)

    if "__interrupt__" in final_state:
        print(
            "\nPaused for human review. Resume with:\n"
            f'  python -m triage_agent.run --issue-url "{args.issue_url}" '
            "--decision approve|edit|reject --reviewer <name>"
        )
    else:
        print(f"\nreview: {final_state['review']}")


if __name__ == "__main__":
    main()
