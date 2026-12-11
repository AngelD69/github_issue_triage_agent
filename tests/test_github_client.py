"""Tests for GitHubClient, with requests.Session fully mocked (no live network)."""

from unittest.mock import MagicMock

import pytest

from triage_agent.config import Settings
from triage_agent.github_client import DraftOnlyError, GitHubClient, GitHubError


def _response(status_code=200, json_data=None, headers=None, text=""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json.return_value = json_data
    resp.text = text
    return resp


@pytest.fixture
def draft_only_settings() -> Settings:
    return Settings(draft_only=True, github_token="fake-token")


@pytest.fixture
def live_settings() -> Settings:
    return Settings(draft_only=False, github_token="fake-token")


def _client(settings, tmp_path, session=None) -> GitHubClient:
    return GitHubClient(settings=settings, session=session or MagicMock(), cache_dir=tmp_path)


def test_fetch_issues_filters_pull_requests_and_paginates(draft_only_settings, tmp_path):
    session = MagicMock()
    # per_page = min(100, max_issues) = 2, so a full page of 2 raw items
    # signals "there may be more" and triggers a second page fetch.
    page1 = [{"number": 1, "title": "a"}, {"number": 2, "title": "b", "pull_request": {}}]
    page2 = [{"number": 3, "title": "c"}]
    session.get.side_effect = [
        _response(200, page1, headers={"ETag": "etag1"}),
        _response(200, page2, headers={"ETag": "etag2"}),
    ]
    client = _client(draft_only_settings, tmp_path, session)

    issues = client.fetch_issues("owner/repo", state="all", max_issues=2)

    assert [i["number"] for i in issues] == [1, 3]
    assert session.get.call_count == 2


def test_fetch_issue_returns_single_issue(draft_only_settings, tmp_path):
    session = MagicMock()
    session.get.return_value = _response(200, {"number": 5, "title": "x"}, headers={"ETag": "e"})
    client = _client(draft_only_settings, tmp_path, session)

    issue = client.fetch_issue("owner/repo", 5)

    assert issue == {"number": 5, "title": "x"}


def test_fetch_issue_comments_caps_at_max_comments(draft_only_settings, tmp_path):
    session = MagicMock()
    comments = [{"id": n, "body": f"comment {n}"} for n in range(5)]
    session.get.return_value = _response(200, comments, headers={"ETag": "e"})
    client = _client(draft_only_settings, tmp_path, session)

    result = client.fetch_issue_comments("owner/repo", 1, max_comments=3)

    assert len(result) == 3
    assert result[0]["id"] == 0


def test_fetch_issues_respects_max_issues(draft_only_settings, tmp_path):
    session = MagicMock()
    page = [{"number": n} for n in range(100)]
    session.get.return_value = _response(200, page, headers={"ETag": "e"})
    client = _client(draft_only_settings, tmp_path, session)

    issues = client.fetch_issues("owner/repo", max_issues=5)

    assert len(issues) == 5


def test_get_uses_etag_cache_on_304(draft_only_settings, tmp_path):
    session = MagicMock()
    session.get.side_effect = [
        _response(200, [{"number": 1}], headers={"ETag": "abc"}),
        _response(304),
    ]
    client = _client(draft_only_settings, tmp_path, session)

    first = client._get("https://api.github.com/repos/owner/repo/issues")
    second = client._get("https://api.github.com/repos/owner/repo/issues")

    assert first == second == [{"number": 1}]
    second_call_headers = session.get.call_args.kwargs["headers"]
    assert second_call_headers["If-None-Match"] == "abc"


def test_get_raises_github_error_on_rate_limit(draft_only_settings, tmp_path):
    session = MagicMock()
    session.get.return_value = _response(
        403, headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "123"}
    )
    client = _client(draft_only_settings, tmp_path, session)

    with pytest.raises(GitHubError, match="rate limit"):
        client._get("https://api.github.com/repos/owner/repo/issues")


def test_get_raises_github_error_on_404(draft_only_settings, tmp_path):
    session = MagicMock()
    session.get.return_value = _response(404, text="Not Found")
    client = _client(draft_only_settings, tmp_path, session)

    with pytest.raises(GitHubError, match="not found"):
        client._get("https://api.github.com/repos/owner/repo/contents/missing.md")


def test_fetch_docs_decodes_readme_and_docs_folder(draft_only_settings, tmp_path):
    import base64

    session = MagicMock()

    def encoded(text: str) -> dict:
        return {"content": base64.b64encode(text.encode()).decode()}

    session.get.side_effect = [
        _response(200, encoded("# Readme"), headers={"ETag": "e1"}),
        _response(200, [{"type": "file", "name": "guide.md"}], headers={"ETag": "e2"}),
        _response(200, encoded("# Guide"), headers={"ETag": "e3"}),
    ]
    client = _client(draft_only_settings, tmp_path, session)

    docs = client.fetch_docs("owner/repo")

    assert docs == {"README.md": "# Readme", "docs/guide.md": "# Guide"}


def test_fetch_docs_tolerates_missing_docs_folder(draft_only_settings, tmp_path):
    import base64

    session = MagicMock()
    session.get.side_effect = [
        _response(200, {"content": base64.b64encode(b"# Readme").decode()}),
        _response(404, text="Not Found"),
    ]
    client = _client(draft_only_settings, tmp_path, session)

    docs = client.fetch_docs("owner/repo")

    assert docs == {"README.md": "# Readme"}


def test_post_comment_refuses_without_approval_when_draft_only(draft_only_settings, tmp_path):
    client = _client(draft_only_settings, tmp_path)

    with pytest.raises(DraftOnlyError):
        client.post_comment("owner/repo", 1, "hello")

    client.session.post.assert_not_called()


def test_add_labels_refuses_without_approval_when_draft_only(draft_only_settings, tmp_path):
    client = _client(draft_only_settings, tmp_path)

    with pytest.raises(DraftOnlyError):
        client.add_labels("owner/repo", 1, ["bug"])

    client.session.post.assert_not_called()


def test_post_comment_succeeds_when_approved(draft_only_settings, tmp_path):
    session = MagicMock()
    session.post.return_value = _response(201, {"id": 42})
    client = _client(draft_only_settings, tmp_path, session)

    result = client.post_comment("owner/repo", 1, "hello", approved=True)

    assert result == {"id": 42}
    session.post.assert_called_once()


def test_post_comment_runs_without_approval_when_draft_only_is_false(live_settings, tmp_path):
    session = MagicMock()
    session.post.return_value = _response(201, {"id": 43})
    client = _client(live_settings, tmp_path, session)

    result = client.post_comment("owner/repo", 1, "hello")

    assert result == {"id": 43}


def test_add_labels_succeeds_when_approved(draft_only_settings, tmp_path):
    session = MagicMock()
    session.post.return_value = _response(200, {"labels": ["bug"]})
    client = _client(draft_only_settings, tmp_path, session)

    result = client.add_labels("owner/repo", 1, ["bug"], approved=True)

    assert result == {"labels": ["bug"]}


def test_post_comment_raises_github_error_on_failure(draft_only_settings, tmp_path):
    session = MagicMock()
    session.post.return_value = _response(422, text="Validation Failed")
    client = _client(draft_only_settings, tmp_path, session)

    with pytest.raises(GitHubError):
        client.post_comment("owner/repo", 1, "hello", approved=True)
