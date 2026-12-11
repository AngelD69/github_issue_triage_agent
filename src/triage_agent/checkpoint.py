"""Persistent LangGraph checkpointer (SQLite), needed so a run can pause at
the human-review interrupt and be resumed later -- possibly by a different
process (e.g. a later API request).
"""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from triage_agent.config import Settings, get_settings


def make_thread_id(repo: str, issue_number: int) -> str:
    """Build a checkpointer thread_id that is also safe to use as a URL path segment.

    Avoids "/" (a path separator) and "#" (a URL fragment delimiter) --
    both would otherwise get mangled when this id is used in an API path.
    """
    return f"{repo.replace('/', '--')}--issue-{issue_number}"


def get_sqlite_checkpointer(settings: Settings | None = None) -> SqliteSaver:
    """Open (creating if needed) the persistent SQLite checkpointer."""
    settings = settings or get_settings()
    db_path = Path(settings.checkpoint_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver
