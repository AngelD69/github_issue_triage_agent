"""Langfuse tracing: one trace per graph run, one span per node.

Entirely optional. With no LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY configured,
get_langfuse_client() returns None and every helper here becomes a no-op --
nothing else in the codebase needs to check whether tracing is on.
"""

from collections.abc import Callable
from contextlib import contextmanager
from functools import wraps
from typing import Any

from langfuse import Langfuse, LangfuseOtelSpanAttributes, propagate_attributes
from opentelemetry import trace as otel_trace

from triage_agent.config import Settings, get_settings

_client_cache: dict[str, Langfuse | None] = {}


def get_langfuse_client(settings: Settings | None = None) -> Langfuse | None:
    """Return a (cached) Langfuse client, or None if tracing isn't configured."""
    settings = settings or get_settings()
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None
    cache_key = f"{settings.langfuse_public_key}:{settings.langfuse_host}"
    if cache_key not in _client_cache:
        _client_cache[cache_key] = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    return _client_cache[cache_key]


class TraceHandle:
    """A no-op-safe handle for the current trace's client and root span.

    `add_tag` lets code outside any node (e.g. the caller, once a run's
    final category is known) add a trace-level tag after the root span
    was created -- trace-level tags live only on the root observation, so
    they can't be set from a child node's own span.
    """

    def __init__(
        self, client: Langfuse | None, root_otel_span: Any, initial_tags: list[str]
    ) -> None:
        self.client = client
        self._root_otel_span = root_otel_span
        self._tags = list(initial_tags)

    def add_tag(self, tag: str) -> None:
        if self.client is None or tag in self._tags:
            return
        self._tags.append(tag)
        self._root_otel_span.set_attribute(LangfuseOtelSpanAttributes.TRACE_TAGS, self._tags)

    def get_trace_id(self) -> str | None:
        if self.client is None:
            return None
        return self.client.get_current_trace_id()


_NOOP_HANDLE = TraceHandle(None, None, [])


@contextmanager
def traced_run(settings: Settings | None = None, *, repo: str, issue_number: int):
    """Open one Langfuse trace for a full graph run. Yields a TraceHandle.

    No-op (yields a handle whose client is None) when tracing isn't configured.
    """
    settings = settings or get_settings()
    client = get_langfuse_client(settings)
    if client is None:
        yield _NOOP_HANDLE
        return

    tag = f"issue-{issue_number}"
    try:
        with propagate_attributes(tags=[tag], session_id=f"{repo}#{issue_number}"):
            with client.start_as_current_observation(
                name="triage_run",
                as_type="agent",
                input={"repo": repo, "issue_number": issue_number},
            ):
                handle = TraceHandle(client, otel_trace.get_current_span(), [tag])
                yield handle
    finally:
        client.flush()


def traced_node(
    node_fn: Callable[..., dict], name: str, settings: Settings | None = None
) -> Callable[..., dict]:
    """Wrap a graph node callable (already bound to its other kwargs, e.g. via
    functools.partial) so its call becomes one Langfuse span: latency, the
    state it ran on as input, its returned update as output, and the
    exception if it raised one.

    Returns `node_fn` unchanged (no wrapping at all) when tracing isn't
    configured for the given settings, decided once at graph-build time.
    """
    client = get_langfuse_client(settings)
    if client is None:
        return node_fn

    @wraps(node_fn)
    def wrapped(state, *args, **kwargs):
        with client.start_as_current_observation(
            name=name, as_type="span", input=state.model_dump(mode="json")
        ) as span:
            try:
                result = node_fn(state, *args, **kwargs)
            except Exception as exc:
                span.update(level="ERROR", status_message=str(exc))
                raise
            span.update(output=result)
            return result

    return wrapped
