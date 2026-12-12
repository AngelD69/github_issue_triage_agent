"""Smoke test for llm.call_structured, with the Groq client mocked (no network)."""

from unittest.mock import MagicMock, patch

import pytest

from triage_agent.config import Settings
from triage_agent.llm import MissingAPIKeyError, call_structured, get_client
from triage_agent.schemas import IssueCategory, IssueClassification


def _mock_client(content: str, usage=None) -> MagicMock:
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    client.chat.completions.create.return_value = MagicMock(choices=[choice], usage=usage)
    return client


def test_call_structured_parses_valid_json():
    valid_json = IssueClassification(
        category=IssueCategory.BUG, confidence=0.9, short_reason="crash on launch"
    ).model_dump_json()
    client = _mock_client(valid_json)

    result = call_structured(
        client=client,
        model="openai/gpt-oss-120b",
        prompt="classify this issue",
        response_model=IssueClassification,
    )

    assert result.category == IssueCategory.BUG
    assert result.confidence == 0.9
    client.chat.completions.create.assert_called_once()


def test_call_structured_returns_usage_when_requested():
    valid_json = IssueClassification(
        category=IssueCategory.BUG, confidence=0.9, short_reason="crash on launch"
    ).model_dump_json()
    usage = MagicMock(prompt_tokens=42, completion_tokens=7)
    client = _mock_client(valid_json, usage=usage)

    result, call_usage = call_structured(
        client=client,
        model="openai/gpt-oss-120b",
        prompt="classify this issue",
        response_model=IssueClassification,
        return_usage=True,
    )

    assert result.category == IssueCategory.BUG
    assert call_usage.prompt_tokens == 42
    assert call_usage.completion_tokens == 7
    assert call_usage.estimate_cost_usd("openai/gpt-oss-120b") > 0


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
        model="openai/gpt-oss-120b",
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
            model="openai/gpt-oss-120b",
            prompt="classify this issue",
            response_model=IssueClassification,
            max_retries=1,
        )
        assert False, "expected ValidationError"
    except Exception as exc:
        assert "confidence" in str(exc)
    assert client.chat.completions.create.call_count == 2


def test_call_structured_emits_a_langfuse_generation_span_when_configured(tmp_path):
    valid_json = IssueClassification(
        category=IssueCategory.BUG, confidence=0.9, short_reason="crash on launch"
    ).model_dump_json()
    usage = MagicMock(prompt_tokens=42, completion_tokens=7)
    client = _mock_client(valid_json, usage=usage)
    settings = Settings(
        langfuse_public_key="pk",
        langfuse_secret_key="sk",
        cost_log_path=str(tmp_path / "cost_log.jsonl"),
    )

    generation_mock = MagicMock()
    langfuse_mock = MagicMock()
    langfuse_mock.start_as_current_observation.return_value.__enter__.return_value = generation_mock

    with patch("triage_agent.llm.get_langfuse_client", return_value=langfuse_mock):
        result = call_structured(
            client=client,
            model="openai/gpt-oss-120b",
            prompt="classify this issue",
            response_model=IssueClassification,
            settings=settings,
        )

    assert result.category == IssueCategory.BUG
    langfuse_mock.start_as_current_observation.assert_called_once()
    assert langfuse_mock.start_as_current_observation.call_args.kwargs["as_type"] == "generation"
    generation_mock.update.assert_called_once()
    usage_details = generation_mock.update.call_args.kwargs["usage_details"]
    assert usage_details == {"input": 42, "output": 7}


def test_get_client_raises_clear_error_when_api_key_missing():
    settings = Settings(groq_api_key="", groq_base_url="https://api.groq.com/openai/v1")
    with pytest.raises(MissingAPIKeyError, match="GROQ_API_KEY"):
        get_client(settings)


def test_get_client_succeeds_when_api_key_set():
    settings = Settings(groq_api_key="fake-key", groq_base_url="https://api.groq.com/openai/v1")
    client = get_client(settings)
    assert client.api_key == "fake-key"
