"""Smoke test for llm.call_structured, with the Groq client mocked (no network)."""

from unittest.mock import MagicMock

from triage_agent.llm import call_structured
from triage_agent.schemas import IssueCategory, IssueClassification


def _mock_client(content: str) -> MagicMock:
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    client.chat.completions.create.return_value = MagicMock(choices=[choice])
    return client


def test_call_structured_parses_valid_json():
    valid_json = IssueClassification(
        category=IssueCategory.BUG, confidence=0.9, short_reason="crash on launch"
    ).model_dump_json()
    client = _mock_client(valid_json)

    result = call_structured(
        client=client,
        model="llama-3.3-70b-versatile",
        prompt="classify this issue",
        response_model=IssueClassification,
    )

    assert result.category == IssueCategory.BUG
    assert result.confidence == 0.9
    client.chat.completions.create.assert_called_once()


def test_call_structured_retries_on_invalid_json_then_succeeds():
    client = MagicMock()
    bad_choice = MagicMock()
    bad_choice.message.content = '{"category": "bug", "confidence": 99, "short_reason": "x"}'
    good_json = IssueClassification(
        category=IssueCategory.BUG, confidence=0.5, short_reason="retried ok"
    ).model_dump_json()
    good_choice = MagicMock()
    good_choice.message.content = good_json

    client.chat.completions.create.side_effect = [
        MagicMock(choices=[bad_choice]),
        MagicMock(choices=[good_choice]),
    ]

    result = call_structured(
        client=client,
        model="llama-3.3-70b-versatile",
        prompt="classify this issue",
        response_model=IssueClassification,
        max_retries=2,
    )

    assert result.confidence == 0.5
    assert client.chat.completions.create.call_count == 2


def test_call_structured_raises_after_exhausting_retries():
    client = MagicMock()
    bad_choice = MagicMock()
    bad_choice.message.content = '{"category": "bug", "confidence": 99, "short_reason": "x"}'
    client.chat.completions.create.return_value = MagicMock(choices=[bad_choice])

    try:
        call_structured(
            client=client,
            model="llama-3.3-70b-versatile",
            prompt="classify this issue",
            response_model=IssueClassification,
            max_retries=1,
        )
        assert False, "expected ValidationError"
    except Exception as exc:
        assert "confidence" in str(exc)
    assert client.chat.completions.create.call_count == 2
