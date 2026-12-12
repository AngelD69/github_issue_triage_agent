"""Smoke tests for the Streamlit dashboard, run via Streamlit's AppTest harness.

Exercises demo mode only (TRIAGE_DEMO_MODE=true) so no live API, GitHub, or
LLM calls happen -- same guarantee the deployed demo gives a visitor with
no keys configured.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD_PATH = str(
    Path(__file__).resolve().parent.parent / "src" / "triage_agent" / "dashboard.py"
)


def _run_demo_app() -> AppTest:
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=30)
    at.run()
    return at


def test_demo_mode_renders_without_api(monkeypatch):
    monkeypatch.setenv("TRIAGE_DEMO_MODE", "true")
    at = _run_demo_app()
    assert not at.exception


def test_demo_mode_shows_pending_drafts(monkeypatch):
    monkeypatch.setenv("TRIAGE_DEMO_MODE", "true")
    at = _run_demo_app()
    body_text = " ".join(h.value for h in at.subheader)
    assert "3903" in body_text or "3999" in body_text


def test_demo_mode_approve_removes_draft_from_pending(monkeypatch):
    monkeypatch.setenv("TRIAGE_DEMO_MODE", "true")
    at = _run_demo_app()

    reviewer_inputs = [w for w in at.text_input if w.key and w.key.startswith("reviewer_")]
    assert reviewer_inputs
    reviewer_inputs[0].set_value("alice").run()

    approve_buttons = [b for b in at.button if b.key and b.key.startswith("approve_")]
    assert approve_buttons
    first_thread_id = approve_buttons[0].key.removeprefix("approve_")
    approve_buttons[0].click().run()

    assert not at.exception
    remaining_threads = {
        b.key.removeprefix("approve_") for b in at.button if b.key and b.key.startswith("approve_")
    }
    assert first_thread_id not in remaining_threads
