from triage_agent.config import get_settings


def test_defaults_are_draft_only(monkeypatch):
    monkeypatch.delenv("DRAFT_ONLY", raising=False)
    settings = get_settings()
    assert settings.draft_only is True


def test_groq_base_url_defaults_to_groq():
    settings = get_settings()
    assert settings.groq_base_url == "https://api.groq.com/openai/v1"
