"""Streamlit human-review dashboard.

A thin UI over the FastAPI backend (api.py): lists drafts paused at
human_review, lets a reviewer read the issue/classification/sources,
edit the draft, and approve/edit/reject it -- which calls
POST /drafts/{id}/decision, same as the CLI's --decision flag. This file
never calls GitHubClient or the graph directly; the API (and, inside it,
only the finalize node) is the one place that can post.

Also shows a read-only summary of past decisions (data/agent_runs.jsonl)
and the latest eval scores (eval/results/*.json), when those files exist.

Run with: streamlit run src/triage_agent/dashboard.py
Needs the API running separately: uvicorn triage_agent.api:app
Set TRIAGE_API_URL to point at a non-default API base URL.
"""

import json
import os
from pathlib import Path

import requests
import streamlit as st

API_URL = os.environ.get("TRIAGE_API_URL", "http://localhost:8000")
REVIEWER_KEY = os.environ.get("TRIAGE_REVIEWER_KEY", "")
AGENT_RUNS_LOG = Path("data") / "agent_runs.jsonl"
EVAL_RESULTS_DIR = Path("eval") / "results"
DEMO_MODE = os.environ.get("TRIAGE_DEMO_MODE", "false").lower() in {"1", "true", "yes"}
DEMO_DATA_PATH = Path("demo") / "sample_drafts.json"

st.set_page_config(page_title="Triage Agent Review", layout="wide")
st.title("GitHub Issue Triage -- Review Dashboard")

if DEMO_MODE:
    st.info(
        "Demo mode: showing saved sample drafts, no live API or API keys required. "
        "Approve/edit/reject here don't post anywhere or call an LLM."
    )


def _auth_headers() -> dict[str, str]:
    return {"X-Reviewer-Key": REVIEWER_KEY} if REVIEWER_KEY else {}


def _api_get(path: str) -> list | dict | None:
    try:
        resp = requests.get(f"{API_URL}{path}", headers=_auth_headers(), timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(
            f"Could not reach the API at {API_URL}{path} ({exc}). "
            "Is `uvicorn triage_agent.api:app` running? Set TRIAGE_API_URL if it's "
            "on a different host/port, or run with TRIAGE_DEMO_MODE=true to try the "
            "UI without a live backend."
        )
        return None


def _api_post(path: str, body: dict) -> dict | None:
    try:
        resp = requests.post(f"{API_URL}{path}", json=body, headers=_auth_headers(), timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        detail = ""
        if exc.response is not None:
            try:
                detail = f" -- {exc.response.json().get('detail', '')}"
            except ValueError:
                detail = f" -- {exc.response.text}"
        st.error(f"Request to {path} failed: {exc}{detail}")
        return None


def _load_demo_drafts() -> list[dict]:
    if not DEMO_DATA_PATH.exists():
        st.warning(f"Demo data not found at {DEMO_DATA_PATH}.")
        return []
    return json.loads(DEMO_DATA_PATH.read_text(encoding="utf-8"))


def _load_drafts() -> list[dict]:
    if DEMO_MODE:
        return st.session_state.setdefault("demo_drafts", _load_demo_drafts())
    drafts = _api_get("/drafts")
    return drafts or []


def _submit_decision(
    thread_id: str, action: str, reviewer: str, edited_markdown: str | None
) -> None:
    if DEMO_MODE:
        drafts = st.session_state.get("demo_drafts", [])
        st.session_state["demo_drafts"] = [d for d in drafts if d["thread_id"] != thread_id]
        st.session_state["demo_last_message"] = (
            f"(demo) recorded '{action}' by {reviewer} for {thread_id} -- nothing posted"
        )
        st.rerun()
    result = _api_post(
        f"/drafts/{thread_id}/decision",
        {"action": action, "reviewer": reviewer, "edited_markdown": edited_markdown},
    )
    if result is not None:
        st.success(f"{action} submitted: {result.get('post_result', result)}")
        st.rerun()


def render_draft_card(draft_info: dict) -> None:
    thread_id = draft_info["thread_id"]
    classification = draft_info.get("classification") or {}
    draft = draft_info.get("draft") or {}

    with st.container(border=True):
        st.subheader(f"#{draft_info.get('issue_number', '?')} -- {draft_info.get('title', '')}")
        st.caption(f"repo: {draft_info.get('repo', '?')}  |  thread: {thread_id}")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("**Issue**")
            st.text(draft_info.get("title", ""))

            st.markdown("**Classification**")
            if classification:
                st.write(
                    f"category: `{classification.get('category')}`  "
                    f"confidence: {classification.get('confidence', 0):.2f}"
                )
                st.caption(classification.get("short_reason", ""))

            st.markdown("**Retrieved sources**")
            sources = draft.get("cited_sources") or []
            if sources:
                for url in sources:
                    st.markdown(f"- [{url}]({url})")
            else:
                st.caption("No sources -- agent could not ground a reply.")

            st.markdown("**Draft reply** (edit before approving, if needed)")
            edited_text = st.text_area(
                "draft_markdown",
                value=draft.get("answer_markdown", ""),
                height=220,
                key=f"text_{thread_id}",
                label_visibility="collapsed",
            )

        with col2:
            st.metric("Draft confidence", f"{draft.get('confidence', 0):.2f}")
            st.write("Agent decision:", draft_info.get("agent_decision") or "n/a")
            if draft.get("suggested_labels"):
                st.write("Suggested labels:", ", ".join(draft["suggested_labels"]))

            reviewer = st.text_input("Your name", key=f"reviewer_{thread_id}")

            approve_disabled = not reviewer.strip()
            if st.button("Approve", key=f"approve_{thread_id}", disabled=approve_disabled):
                _submit_decision(thread_id, "approve", reviewer.strip(), None)
            if st.button("Approve edited text", key=f"edit_{thread_id}", disabled=approve_disabled):
                _submit_decision(thread_id, "edit", reviewer.strip(), edited_text)
            if st.button("Reject", key=f"reject_{thread_id}", disabled=approve_disabled):
                _submit_decision(thread_id, "reject", reviewer.strip(), None)
            if not reviewer.strip():
                st.caption("Enter your name to enable the buttons above.")


def render_pending_tab() -> None:
    if DEMO_MODE and st.session_state.get("demo_last_message"):
        st.success(st.session_state.pop("demo_last_message"))
    drafts = _load_drafts()
    if not drafts:
        st.info("No drafts are currently pending review.")
        return
    st.write(f"{len(drafts)} draft(s) pending review.")
    for draft_info in drafts:
        render_draft_card(draft_info)


def render_history_tab() -> None:
    if not AGENT_RUNS_LOG.exists():
        st.info(f"No run history yet -- {AGENT_RUNS_LOG} doesn't exist.")
        return
    lines = AGENT_RUNS_LOG.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line]
    if not records:
        st.info("Run history log is empty.")
        return

    st.write(f"{len(records)} run(s) logged.")
    col1, col2, col3 = st.columns(3)
    with col1:
        posted = sum(1 for r in records if r.get("post_result") == "posted")
        st.metric("Posted to GitHub", posted)
    with col2:
        approved = sum(1 for r in records if r.get("review_action") == "approve")
        st.metric("Approved", approved)
    with col3:
        rejected = sum(1 for r in records if r.get("review_action") == "reject")
        st.metric("Rejected", rejected)

    st.dataframe(
        [
            {
                "issue": r.get("issue_number"),
                "repo": r.get("repo"),
                "category": r.get("category"),
                "agent_decision": r.get("decision"),
                "review_action": r.get("review_action"),
                "post_result": r.get("post_result"),
                "confidence": r.get("confidence"),
                "timestamp": r.get("timestamp"),
            }
            for r in reversed(records)
        ],
        width="stretch",
    )


def render_eval_tab() -> None:
    if not EVAL_RESULTS_DIR.exists():
        st.info(f"No eval results yet -- {EVAL_RESULTS_DIR} doesn't exist.")
        return
    files = sorted(EVAL_RESULTS_DIR.glob("*.json"))
    if not files:
        st.info("No eval result files found.")
        return

    rows = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        aggregate = data.get("aggregate", {})
        rows.append({"file": path.name, "mode": data.get("mode"), **aggregate})
    st.dataframe(rows, width="stretch")
    st.caption(
        "See eval/RESULTS.md for the full write-up, including what each metric means "
        "and known limits of the eval set's ground-truth labels."
    )


tab_pending, tab_history, tab_eval = st.tabs(["Pending review", "Past decisions", "Eval scores"])
with tab_pending:
    render_pending_tab()
with tab_history:
    render_history_tab()
with tab_eval:
    render_eval_tab()
