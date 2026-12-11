import pytest

from triage_agent.schemas import Issue
from triage_agent.state import TriageState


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
