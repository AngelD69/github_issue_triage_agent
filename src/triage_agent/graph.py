"""Builds the LangGraph triage graph:

classify -> search_docs -> grade_results
  (if weak and retry_count < max_search_retries and step_count under the
   hard cap: rewrite_query -> search_docs, looping)
  -> write_reply -> confidence_check -> finalize -> END
"""

from functools import partial

from langgraph.graph import END, StateGraph

from triage_agent.config import Settings, get_settings
from triage_agent.nodes.classify import classify
from triage_agent.nodes.confidence_check import confidence_check
from triage_agent.nodes.finalize import finalize
from triage_agent.nodes.grade_results import grade_results
from triage_agent.nodes.rewrite_query import rewrite_query
from triage_agent.nodes.search_docs import search_docs
from triage_agent.nodes.write_reply import write_reply
from triage_agent.state import TriageState


def _should_retry_search(state: TriageState, settings: Settings) -> bool:
    """Retry only if retrieval was weak, retries remain, and the step cap isn't hit."""
    if state.step_count >= settings.max_steps_per_issue:
        return False
    if state.grade is None:
        return False
    return not state.grade.is_sufficient and state.retry_count < settings.max_search_retries


def build_graph(settings: Settings | None = None):
    """Compile the triage StateGraph using the given (or current) settings."""
    settings = settings or get_settings()
    builder = StateGraph(TriageState)

    builder.add_node("classify", partial(classify, settings=settings))
    builder.add_node("search_docs", partial(search_docs, settings=settings))
    builder.add_node("grade_results", partial(grade_results, settings=settings))
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("write_reply", partial(write_reply, settings=settings))
    builder.add_node("confidence_check", partial(confidence_check, settings=settings))
    builder.add_node("finalize", finalize)

    builder.set_entry_point("classify")
    builder.add_edge("classify", "search_docs")
    builder.add_edge("search_docs", "grade_results")

    builder.add_conditional_edges(
        "grade_results",
        partial(_should_retry_search, settings=settings),
        {True: "rewrite_query", False: "write_reply"},
    )
    builder.add_edge("rewrite_query", "search_docs")

    builder.add_edge("write_reply", "confidence_check")
    builder.add_edge("confidence_check", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile()
