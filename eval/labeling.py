"""Heuristics for deriving eval ground-truth labels from GitHub issue data.

These are necessarily approximate: most real repos don't tag issues with a
clean "type" taxonomy. See eval/README.md for the documented caveats.
"""

import re

from triage_agent.schemas import IssueCategory

EXCLUDE_LABELS = {"rejected ai"}

_CATEGORY_KEYWORDS: list[tuple[str, IssueCategory]] = [
    ("duplicate", IssueCategory.DUPLICATE),
    ("bug", IssueCategory.BUG),
    ("enhancement", IssueCategory.FEATURE),
    ("feature", IssueCategory.FEATURE),
    ("question", IssueCategory.QUESTION),
    ("support", IssueCategory.QUESTION),
]

_DUPLICATE_OF_RE = re.compile(r"(?:duplicate|dup)\s*(?:of)?\s*#(\d+)", re.IGNORECASE)


def should_exclude(labels: list[str]) -> bool:
    """True if this issue is noise (e.g. spam-filtered) and shouldn't be an eval case."""
    return any(label.lower() in EXCLUDE_LABELS for label in labels)


def category_from_labels(labels: list[str]) -> IssueCategory:
    """Best-effort mapping from GitHub labels to IssueCategory; defaults to OTHER."""
    lowered = [label.lower() for label in labels]
    for keyword, category in _CATEGORY_KEYWORDS:
        if any(keyword in label for label in lowered):
            return category
    return IssueCategory.OTHER


def detect_duplicate(labels: list[str], text: str) -> tuple[bool, int | None]:
    """Return (is_duplicate, duplicate_of_issue_number_or_None).

    True if a "duplicate" label is present, or the issue/comment text
    contains a "duplicate of #N" / "dup of #N" style reference.
    """
    match = _DUPLICATE_OF_RE.search(text)
    if any("duplicate" in label.lower() for label in labels):
        return True, int(match.group(1)) if match else None
    if match:
        return True, int(match.group(1))
    return False, None
