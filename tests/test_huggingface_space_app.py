"""Smoke test for deploy/huggingface_space/app.py, the Space's own copy of
the dashboard. Demo mode only -- see tests/test_dashboard.py for the
fuller suite against the main dashboard; this just confirms the deployed
copy didn't drift out of sync and still runs.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

SPACE_APP_PATH = str(
    Path(__file__).resolve().parent.parent / "deploy" / "huggingface_space" / "app.py"
)


def test_space_app_renders_in_demo_mode(monkeypatch):
    monkeypatch.setenv("TRIAGE_DEMO_MODE", "true")
    at = AppTest.from_file(SPACE_APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    body_text = " ".join(h.value for h in at.subheader)
    assert "3903" in body_text or "3999" in body_text
