"""Fetches docs and issues from the configured GitHub repo into data/ as JSON.

Requires GITHUB_REPO (and ideally GITHUB_TOKEN, for rate limit headroom) in
.env. Run with: uv run python scripts/fetch_data.py [--max-issues N]
"""

import argparse
import json
from pathlib import Path

from triage_agent.config import get_settings
from triage_agent.github_client import GitHubClient, GitHubError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=None, help="Defaults to GITHUB_REPO from .env")
    parser.add_argument("--max-issues", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    settings = get_settings()
    repo = args.repo or settings.github_repo
    if not repo:
        raise SystemExit("No repo given: pass --repo, or set GITHUB_REPO in .env")

    client = GitHubClient(settings=settings)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        issues = client.fetch_issues(repo, state="all", max_issues=args.max_issues)
    except GitHubError as exc:
        raise SystemExit(f"Failed to fetch issues: {exc}") from exc

    issues_path = args.out_dir / "issues.json"
    issues_path.write_text(json.dumps(issues, indent=2), encoding="utf-8")
    print(f"Saved {len(issues)} issues to {issues_path}")

    try:
        docs = client.fetch_docs(repo)
    except GitHubError as exc:
        raise SystemExit(f"Failed to fetch docs: {exc}") from exc

    docs_path = args.out_dir / "docs.json"
    docs_path.write_text(json.dumps(docs, indent=2), encoding="utf-8")
    print(f"Saved {len(docs)} docs to {docs_path}")


if __name__ == "__main__":
    main()
