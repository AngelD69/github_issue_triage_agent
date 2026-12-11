from triage_agent.graph import build_graph
from triage_agent.state import TriageState


def test_graph_runs_end_to_end(sample_issue):
    graph = build_graph(max_search_retries=2)
    final_state = graph.invoke(TriageState(issue=sample_issue))
    assert final_state["draft"] is not None
    assert final_state["needs_human_review"] is True
    # stub grade() never reports sufficient, so the retry budget gets used up
    assert final_state["search_attempts"] == 3
