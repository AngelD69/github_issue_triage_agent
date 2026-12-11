"""GitHub REST v3 client: fetch issues, fetch docs, post comments/labels.

Reads use an on-disk ETag cache (If-None-Match / 304) so repeated runs don't
burn rate limit. Posting methods (post_comment, add_labels) are gated by
Settings.draft_only: when draft_only is true, a caller must pass
approved=True to actually post. This is a deliberate single checkpoint for
"a human has already reviewed and approved this exact write" -- it does not
turn draft_only off, and nothing in this module can post on its own.
"""

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import requests

from triage_agent.config import Settings, get_settings

GITHUB_API = "https://api.github.com"


class GitHubError(RuntimeError):
    """Raised for GitHub API errors (HTTP failures, rate limits), with a clear message."""


class DraftOnlyError(RuntimeError):
    """Raised when a posting method is called without explicit approval under DRAFT_ONLY."""


class _ETagCache:
    """A tiny disk cache keyed by request URL, storing the last ETag and body."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, url: str) -> Path:
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.json"

    def get(self, url: str) -> dict[str, Any] | None:
        path = self._path(url)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, url: str, etag: str | None, data: Any) -> None:
        path = self._path(url)
        path.write_text(json.dumps({"etag": etag, "data": data}), encoding="utf-8")


class GitHubClient:
    """Thin GitHub REST client with ETag disk caching and clear error handling."""

    def __init__(
        self,
        settings: Settings | None = None,
        session: requests.Session | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.session = session or requests.Session()
        self.cache = _ETagCache(cache_dir or Path("data") / "github_cache")

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.settings.github_token:
            headers["Authorization"] = f"Bearer {self.settings.github_token}"
        return headers

    def _get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        """GET `url`, using the ETag cache, and raise GitHubError on failure."""
        cache_key = f"{url}?{json.dumps(params or {}, sort_keys=True)}"
        cached = self.cache.get(cache_key)
        headers = self._headers()
        if cached and cached.get("etag"):
            headers["If-None-Match"] = cached["etag"]

        try:
            response = self.session.get(url, headers=headers, params=params, timeout=30)
        except requests.RequestException as exc:
            raise GitHubError(f"Network error calling {url}: {exc}") from exc

        if response.status_code == 304 and cached is not None:
            return cached["data"]

        if response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
            reset = response.headers.get("X-RateLimit-Reset", "unknown")
            raise GitHubError(f"GitHub rate limit exceeded for {url}; resets at epoch {reset}")

        if response.status_code == 404:
            raise GitHubError(f"GitHub resource not found: {url}")

        if response.status_code >= 400:
            raise GitHubError(
                f"GitHub API error {response.status_code} for {url}: {response.text[:300]}"
            )

        data = response.json()
        self.cache.set(cache_key, response.headers.get("ETag"), data)
        return data

    def fetch_issue(self, repo: str, issue_number: int) -> dict[str, Any]:
        """Fetch a single issue by number."""
        return self._get(f"{GITHUB_API}/repos/{repo}/issues/{issue_number}")

    def fetch_issues(
        self, repo: str, state: str = "all", max_issues: int = 100
    ) -> list[dict[str, Any]]:
        """Fetch up to `max_issues` issues (open and/or closed), paginated.

        The GitHub "issues" endpoint also returns pull requests; those are
        filtered out here so only real issues come back.
        """
        issues: list[dict[str, Any]] = []
        page = 1
        per_page = min(100, max_issues) or 1

        while len(issues) < max_issues:
            batch = self._get(
                f"{GITHUB_API}/repos/{repo}/issues",
                params={"state": state, "per_page": per_page, "page": page},
            )
            if not batch:
                break
            issues.extend(item for item in batch if "pull_request" not in item)
            if len(batch) < per_page:
                break
            page += 1

        return issues[:max_issues]

    def fetch_issue_comments(
        self, repo: str, issue_number: int, max_comments: int = 50
    ) -> list[dict[str, Any]]:
        """Fetch up to `max_comments` comments on one issue, oldest first."""
        return self._get(
            f"{GITHUB_API}/repos/{repo}/issues/{issue_number}/comments",
            params={"per_page": min(100, max_comments)},
        )[:max_comments]

    def fetch_docs(self, repo: str) -> dict[str, str]:
        """Fetch README.md and every *.md file under docs/, keyed by path."""
        docs: dict[str, str] = {}

        readme = self._fetch_markdown_file(repo, "README.md")
        if readme is not None:
            docs["README.md"] = readme

        try:
            entries = self._get(f"{GITHUB_API}/repos/{repo}/contents/docs")
        except GitHubError:
            entries = []

        for entry in entries:
            if entry.get("type") == "file" and entry.get("name", "").endswith(".md"):
                path = f"docs/{entry['name']}"
                text = self._fetch_markdown_file(repo, path)
                if text is not None:
                    docs[path] = text

        return docs

    def _fetch_markdown_file(self, repo: str, path: str) -> str | None:
        try:
            data = self._get(f"{GITHUB_API}/repos/{repo}/contents/{path}")
        except GitHubError:
            return None
        content = data.get("content")
        if not content:
            return None
        return base64.b64decode(content).decode("utf-8")

    def post_comment(
        self, repo: str, issue_number: int, body: str, approved: bool = False
    ) -> dict[str, Any]:
        """Post a comment on an issue. Requires approved=True when DRAFT_ONLY is set."""
        self._require_approval(approved)
        url = f"{GITHUB_API}/repos/{repo}/issues/{issue_number}/comments"
        return self._post(url, {"body": body})

    def add_labels(
        self, repo: str, issue_number: int, labels: list[str], approved: bool = False
    ) -> dict[str, Any]:
        """Add labels to an issue. Requires approved=True when DRAFT_ONLY is set."""
        self._require_approval(approved)
        return self._post(
            f"{GITHUB_API}/repos/{repo}/issues/{issue_number}/labels", {"labels": labels}
        )

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self.session.post(url, headers=self._headers(), json=payload, timeout=30)
        except requests.RequestException as exc:
            raise GitHubError(f"Network error posting to {url}: {exc}") from exc

        if response.status_code >= 400:
            raise GitHubError(
                f"GitHub API error {response.status_code} posting to {url}: {response.text[:300]}"
            )
        return response.json()

    def _require_approval(self, approved: bool) -> None:
        if self.settings.draft_only and not approved:
            raise DraftOnlyError(
                "DRAFT_ONLY is enabled; this call needs approved=True from a "
                "human-reviewed call site before it may post to GitHub."
            )


def get_github_client(settings: Settings | None = None) -> GitHubClient:
    """Return a GitHubClient built from the given (or current) settings."""
    return GitHubClient(settings=settings or get_settings())
