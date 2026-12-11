"""Builds eval/dev.jsonl and eval/heldout.jsonl from closed issues of a repo.

Ground-truth labels are derived heuristically from GitHub labels and comment
text -- see eval/README.md for exactly how, and for the dev/heldout
discipline (tune only on dev.jsonl; report final numbers on heldout.jsonl
once).

Run with:
    uv run python scripts/build_eval_set.py [--repo owner/repo] [--max-issues 200]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import random  # noqa: E402

from eval.labeling import category_from_labels, detect_duplicate, should_exclude  # noqa: E402
from eval.schemas import EvalCase  # noqa: E402

from triage_agent.config import get_settings  # noqa: E402
from triage_agent.github_client import GitHubClient, GitHubError  # noqa: E402

_ACCEPTED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}


def _accepted_answer(comments: list[dict]) -> str | None:
    """Best-effort proxy: the last comment from a maintainer, if any."""
    for comment in reversed(comments):
        if comment.get("author_association") in _ACCEPTED_ASSOCIATIONS:
            return comment.get("body")
    return None


def build_cases(client: GitHubClient, repo: str, max_issues: int) -> list[EvalCase]:
    issues = client.fetch_issues(repo, state="closed", max_issues=max_issues)
    cases: list[EvalCase] = []

    for issue in issues:
        labels = [label["name"] for label in issue.get("labels", [])]
        if should_exclude(labels):
            continue

        try:
            comments = client.fetch_issue_comments(repo, issue["number"], max_comments=20)
        except GitHubError:
            comments = []

        combined_text = (issue.get("body") or "") + "\n".join(
            comment.get("body", "") for comment in comments
        )
        is_duplicate, duplicate_of = detect_duplicate(labels, combined_text)

        cases.append(
            EvalCase(
                repo=repo,
                issue_number=issue["number"],
                title=issue["title"],
                body=issue.get("body") or "",
                labels=labels,
                true_category=category_from_labels(labels),
                is_duplicate=is_duplicate,
                duplicate_of=duplicate_of,
                accepted_answer=_accepted_answer(comments),
                source_url=issue.get(
                    "html_url", f"https://github.com/{repo}/issues/{issue['number']}"
                ),
            )
        )

    return cases


def _write_jsonl(path: Path, cases: list[EvalCase]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(case.model_dump_json() + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--max-issues", type=int, default=200)
    parser.add_argument("--dev-fraction", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("eval"))
    args = parser.parse_args()

    settings = get_settings()
    repo = args.repo or settings.eval_repo or settings.github_repo
    if not repo:
        raise SystemExit("No repo given: pass --repo, or set EVAL_REPO/GITHUB_REPO in .env")

    client = GitHubClient(settings=settings)
    cases = build_cases(client, repo, args.max_issues)
    if not cases:
        raise SystemExit(f"No eligible closed issues found in {repo}")

    rng = random.Random(args.seed)
    shuffled = list(cases)
    rng.shuffle(shuffled)
    split = round(len(shuffled) * args.dev_fraction)
    dev, heldout = shuffled[:split], shuffled[split:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.out_dir / "dev.jsonl", dev)
    _write_jsonl(args.out_dir / "heldout.jsonl", heldout)

    print(f"Wrote {len(dev)} dev cases and {len(heldout)} heldout cases from {repo}.")


if __name__ == "__main__":
    main()
