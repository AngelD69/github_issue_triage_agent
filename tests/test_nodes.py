from triage_agent.nodes.classify import classify
from triage_agent.nodes.confidence import confidence
from triage_agent.nodes.grade import grade, should_retry_search
from triage_agent.nodes.search import search
from triage_agent.nodes.write import write
from triage_agent.state import TriageState


def test_classify_sets_classification(sample_state: TriageState):
    result = classify(sample_state)
    assert result["classification"].category is not None


def test_search_falls_back_to_issue_title(sample_state: TriageState):
    result = search(sample_state)
    assert result["query"] == sample_state.issue.title


def test_grade_increments_search_attempts(sample_state: TriageState):
    result = grade(sample_state)
    assert result["search_attempts"] == 1


def test_should_retry_search_respects_max_retries(sample_state: TriageState):
    state = sample_state.model_copy(update=grade(sample_state))
    assert should_retry_search(state, max_retries=2) is True

    exhausted = state.model_copy(update={"search_attempts": 5})
    assert should_retry_search(exhausted, max_retries=2) is False


def test_write_collects_sources_from_retrieval(sample_state: TriageState):
    state = sample_state.model_copy(update=grade(sample_state))
    result = write(state)
    assert result["draft"].sources == []


def test_confidence_flags_human_review(sample_state: TriageState):
    result = confidence(sample_state)
    assert result["confidence"].needs_human_review is True
