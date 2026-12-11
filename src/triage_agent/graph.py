"""Builds the LangGraph triage graph:

new issue -> classify -> search -> grade
  (if weak: retry search, max `max_search_retries`)
  -> write -> confidence -> review -> END
"""

from functools import partial

from langgraph.graph import END, StateGraph

from triage_agent.nodes.classify import classify
from triage_agent.nodes.confidence import confidence
from triage_agent.nodes.grade import grade, should_retry_search
from triage_agent.nodes.review import review
from triage_agent.nodes.search import search
from triage_agent.nodes.write import write
from triage_agent.state import TriageState


def build_graph(max_search_retries: int = 2):
    """Compile the triage StateGraph, capping search retries at `max_search_retries`."""
    builder = StateGraph(TriageState)

    builder.add_node("classify", classify)
    builder.add_node("search", search)
    builder.add_node("grade", grade)
    builder.add_node("write", write)
    builder.add_node("confidence", confidence)
    builder.add_node("review", review)

    builder.set_entry_point("classify")
    builder.add_edge("classify", "search")
    builder.add_edge("search", "grade")

    builder.add_conditional_edges(
        "grade",
        partial(should_retry_search, max_retries=max_search_retries),
        {True: "search", False: "write"},
    )

    builder.add_edge("write", "confidence")
    builder.add_edge("confidence", "review")
    builder.add_edge("review", END)

    return builder.compile()
