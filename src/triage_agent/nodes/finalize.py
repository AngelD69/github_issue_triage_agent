"""Finalize node: the graph's terminal node. Logs the run; never posts to GitHub.

DRAFT_ONLY means this agent never posts on its own -- the actual
approve/edit/reject decision happens outside the graph (e.g. via the
Streamlit dashboard or a human reading the CLI output).
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from triage_agent.schemas import TraceStep
from triage_agent.state import TriageState

_DEFAULT_LOG_PATH = Path("data") / "agent_runs.jsonl"


def finalize(state: TriageState, log_path: Path | None = None) -> dict:
    """Append a one-line run summary to the local log and close out the trace."""
    log_path = log_path or _DEFAULT_LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "issue_number": state.issue.number,
        "repo": state.issue.repo,
        "category": state.classification.category.value if state.classification else None,
        "decision": state.decision.value if state.decision else None,
        "confidence": state.draft.confidence if state.draft else None,
        "retry_count": state.retry_count,
        "step_count": state.step_count,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    trace = TraceStep(node="finalize", summary=f"logged to {log_path}")
    return {"trace": [*state.trace, trace], "step_count": state.step_count + 1}
