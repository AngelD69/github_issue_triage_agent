"""Builds the LangGraph triage graph:

guard_issue -> classify -> search_docs -> grade_results
  (if weak and retry_count < max_search_retries and step_count under the
   hard cap: rewrite_query -> search_docs, looping)
  -> write_reply -> confidence_check -> human_review -> finalize -> END

human_review pauses the run via interrupt() until a ReviewDecision is
supplied, which requires the graph to be compiled with a checkpointer.
"""

from functools import partial

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from triage_agent.config import Settings, get_settings
from triage_agent.nodes.classify import classify
from triage_agent.nodes.confidence_check import confidence_check
from triage_agent.nodes.finalize import finalize
from triage_agent.nodes.grade_results import grade_results
from triage_agent.nodes.guard_issue import guard_issue
from triage_agent.nodes.human_review import human_review
from triage_agent.nodes.rewrite_query import rewrite_query
from triage_agent.nodes.search_docs import search_docs
from triage_agent.nodes.write_reply import write_reply
from triage_agent.observability import traced_node
from triage_agent.state import TriageState


def _should_retry_search(state: TriageState, settings: Settings) -> bool:
    """Retry only if retrieval was weak, retries remain, and the step cap isn't hit."""
    if state.step_count >= settings.max_steps_per_issue:
        return False
    if state.grade is None:
        return False
    return not state.grade.is_sufficient and state.retry_count < settings.max_search_retries


def build_graph(settings: Settings | None = None, checkpointer=None):
    """Compile the triage StateGraph using the given (or current) settings.

    `checkpointer` defaults to an in-memory saver (fine for a single
    process/CLI run or tests). Pass a persistent one (see checkpoint.py)
    when a run must be resumable from a later process, e.g. the API.
    """
    settings = settings or get_settings()
    builder = StateGraph(TriageState)

    def _traced(node_fn, name):
        return traced_node(node_fn, name, settings=settings)

    builder.add_node("guard_issue", _traced(partial(guard_issue, settings=settings), "guard_issue"))
    builder.add_node("classify", _traced(partial(classify, settings=settings), "classify"))
    builder.add_node("search_docs", _traced(partial(search_docs, settings=settings), "search_docs"))
    builder.add_node(
        "grade_results", _traced(partial(grade_results, settings=settings), "grade_results")
    )
    builder.add_node("rewrite_query", _traced(rewrite_query, "rewrite_query"))
    builder.add_node("write_reply", _traced(partial(write_reply, settings=settings), "write_reply"))
    builder.add_node(
        "confidence_check",
        _traced(partial(confidence_check, settings=settings), "confidence_check"),
    )
    builder.add_node("human_review", _traced(human_review, "human_review"))
    builder.add_node("finalize", _traced(partial(finalize, settings=settings), "finalize"))

    builder.set_entry_point("guard_issue")
    builder.add_edge("guard_issue", "classify")
    builder.add_edge("classify", "search_docs")
    builder.add_edge("search_docs", "grade_results")

    builder.add_conditional_edges(
        "grade_results",
        partial(_should_retry_search, settings=settings),
        {True: "rewrite_query", False: "write_reply"},
    )
    builder.add_edge("rewrite_query", "search_docs")

    builder.add_edge("write_reply", "confidence_check")
    builder.add_edge("confidence_check", "human_review")
    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
