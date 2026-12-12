from unittest.mock import MagicMock, patch

import pytest

from triage_agent.config import Settings
from triage_agent.observability import (
    TraceHandle,
    get_langfuse_client,
    traced_node,
    traced_run,
)


@pytest.fixture(autouse=True)
def _clear_client_cache():
    import triage_agent.observability as obs

    obs._client_cache.clear()
    yield
    obs._client_cache.clear()


def test_get_langfuse_client_is_none_without_keys():
    settings = Settings(langfuse_public_key="", langfuse_secret_key="")
    assert get_langfuse_client(settings) is None


def test_get_langfuse_client_builds_and_caches_when_keys_present():
    settings = Settings(langfuse_public_key="pk", langfuse_secret_key="sk")
    with patch("triage_agent.observability.Langfuse") as langfuse_cls:
        client1 = get_langfuse_client(settings)
        client2 = get_langfuse_client(settings)

    langfuse_cls.assert_called_once()
    assert client1 is client2


def test_traced_run_is_noop_without_keys():
    settings = Settings(langfuse_public_key="", langfuse_secret_key="")
    with traced_run(settings, repo="o/r", issue_number=1) as handle:
        assert handle.client is None
        handle.add_tag("category-bug")  # must not raise
        assert handle.get_trace_id() is None


def test_traced_node_returns_node_unchanged_without_keys():
    settings = Settings(langfuse_public_key="", langfuse_secret_key="")

    def my_node(state):
        return {"x": 1}

    wrapped = traced_node(my_node, "my_node", settings=settings)
    assert wrapped is my_node


def test_traced_node_wraps_and_forwards_result_and_errors_when_configured(sample_state):
    settings = Settings(langfuse_public_key="pk", langfuse_secret_key="sk")
    span_mock = MagicMock()
    client_mock = MagicMock()
    client_mock.start_as_current_observation.return_value.__enter__.return_value = span_mock

    def ok_node(state):
        return {"ok": True}

    def failing_node(state):
        raise ValueError("boom")

    with patch("triage_agent.observability.get_langfuse_client", return_value=client_mock):
        wrapped_ok = traced_node(ok_node, "ok_node", settings=settings)
        result = wrapped_ok(sample_state)
        assert result == {"ok": True}
        span_mock.update.assert_called_once()
        assert span_mock.update.call_args.kwargs["output"] == {"ok": True}

        wrapped_fail = traced_node(failing_node, "failing_node", settings=settings)
        with pytest.raises(ValueError):
            wrapped_fail(sample_state)
        assert any(call.kwargs.get("level") == "ERROR" for call in span_mock.update.call_args_list)


def test_trace_handle_add_tag_sets_attribute_on_root_span_once():
    otel_span_mock = MagicMock()
    client_mock = MagicMock()
    handle = TraceHandle(client_mock, otel_span_mock, ["issue-1"])

    handle.add_tag("category-bug")
    handle.add_tag("category-bug")  # duplicate, should not re-set

    otel_span_mock.set_attribute.assert_called_once_with(
        "langfuse.trace.tags", ["issue-1", "category-bug"]
    )
