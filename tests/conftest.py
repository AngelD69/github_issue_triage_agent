import pytest

from triage_agent.schemas import Issue
from triage_agent.state import TriageState


@pytest.fixture(autouse=True)
def _default_groq_api_key(monkeypatch):
    """Every test constructs Settings() without a real GROQ_API_KEY and relies
    on call_structured being mocked, not on a real client -- but Settings()
    still reads GROQ_API_KEY from the environment for any field a test
    doesn't pass explicitly. Locally that's masked by a real key in .env;
    in CI there's no .env at all, so get_client()'s fail-fast check (added
    for a clear error on a real missing key) breaks every one of those
    tests. A dummy key here keeps that check a no-op for every test unless
    a test explicitly overrides groq_api_key itself (e.g. test_llm.py's
    MissingAPIKeyError tests, which pass groq_api_key="" explicitly).
    """
    monkeypatch.setenv("GROQ_API_KEY", "test-dummy-key")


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
