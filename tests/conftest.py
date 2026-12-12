import pytest

from triage_agent.schemas import Issue
from triage_agent.state import TriageState


@pytest.fixture(autouse=True)
def _isolate_settings_from_local_env(monkeypatch):
    """Most tests construct Settings() without overriding every field, which
    means pydantic-settings falls through to whatever's in the real local
    .env (or CI's lack of one). Two concrete bugs came from that gap:

    - GROQ_API_KEY unset -> get_client()'s fail-fast check broke 18 tests
      in CI (no .env there), while passing locally only because .env has a
      real key.
    - REVIEWER_API_KEY present in .env (added for a real Render deploy)
      silently made require_reviewer_key() start enforcing auth on tests
      that never send the header, failing locally in the opposite
      direction CI would have (a key present, not absent).

    Forcing both to known values here keeps every test's behavior
    independent of whatever secrets happen to be in the developer's local
    .env. A test that explicitly passes its own value (e.g. test_llm.py's
    MissingAPIKeyError tests passing groq_api_key="", or test_api.py's
    reviewer-key test passing reviewer_api_key="s3cret") still does,
    since an explicit kwarg always wins over the environment.
    """
    monkeypatch.setenv("GROQ_API_KEY", "test-dummy-key")
    monkeypatch.setenv("REVIEWER_API_KEY", "")


@pytest.fixture
def sample_issue() -> Issue:
    return Issue(
        number=1,
        title="App crashes on startup",
        body="Running on Windows 11, the app crashes immediately.",
        author="octocat",
        repo="AngelD69/github_issue_triage_agent",
    )


@pytest.fixture
def sample_state(sample_issue: Issue) -> TriageState:
    return TriageState(issue=sample_issue)
