"""GitHub REST client.

Stub for Phase 1 scaffold: defines the shape of the client. Real fetch/post
methods (with caching, per rule 9 of SPEC.md) land in a later phase.
"""

from github import Github

from triage_agent.config import Settings, get_settings


def get_github_client(settings: Settings | None = None) -> Github:
    """Return an authenticated PyGithub client for the configured repo."""
    settings = settings or get_settings()
    return Github(settings.github_token)
