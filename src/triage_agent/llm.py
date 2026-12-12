"""OpenAI-compatible client for Groq, plus a structured-output helper.

Keeping the client construction and the retry/validation logic here means no
other module needs to know which provider is behind the OpenAI-compatible API.
"""

import time
from dataclasses import dataclass
from typing import TypeVar

from openai import OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from triage_agent.config import Settings, get_settings
from triage_agent.guardrails import CostTracker
from triage_agent.observability import get_langfuse_client

T = TypeVar("T", bound=BaseModel)


class MissingAPIKeyError(RuntimeError):
    """Raised when GROQ_API_KEY is not configured, before any API call is attempted."""


# Approximate Groq pricing, USD per 1M tokens. These are rough, may drift
# from Groq's live pricing (check https://groq.com/pricing), and exist only
# to give eval cost numbers a rough order of magnitude -- update them if you
# need accurate cost tracking.
_APPROX_PRICE_PER_1M_TOKENS: dict[str, dict[str, float]] = {
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.75},
    "openai/gpt-oss-20b": {"input": 0.10, "output": 0.50},
}
_DEFAULT_PRICE = {"input": 0.20, "output": 0.20}


@dataclass
class CallUsage:
    """Token usage for one LLM call, used for approximate cost tracking."""

    prompt_tokens: int
    completion_tokens: int

    def estimate_cost_usd(self, model: str) -> float:
        price = _APPROX_PRICE_PER_1M_TOKENS.get(model, _DEFAULT_PRICE)
        return (
            self.prompt_tokens * price["input"] + self.completion_tokens * price["output"]
        ) / 1_000_000


def get_client(settings: Settings | None = None) -> OpenAI:
    """Return an OpenAI-compatible client pointed at the configured Groq endpoint.

    Raises MissingAPIKeyError immediately if GROQ_API_KEY isn't set, instead of
    letting every LLM call fail later with an opaque 401 from the provider.
    """
    settings = settings or get_settings()
    if not settings.groq_api_key:
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not set. Add it to .env (see .env.example), or -- if this "
            "is a hosted demo -- set TRIAGE_DEMO_MODE=true instead so no LLM calls are made."
        )
    return OpenAI(api_key=settings.groq_api_key, base_url=settings.groq_base_url)


def _create_with_rate_limit_retry(
    client: OpenAI, max_rate_limit_retries: int = 5, base_delay_seconds: float = 2.0, **kwargs
):
    """client.chat.completions.create(), retrying on 429s with exponential backoff."""
    for attempt in range(max_rate_limit_retries + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError:
            if attempt == max_rate_limit_retries:
                raise
            time.sleep(base_delay_seconds * (2**attempt))


def _call_structured_impl(
    client: OpenAI,
    model: str,
    prompt: str,
    response_model: type[T],
    max_retries: int,
    settings: Settings | None,
) -> tuple[T, CallUsage]:
    """Core retry/validation loop. Always returns (parsed, usage)."""
    messages = [{"role": "user", "content": prompt}]
    last_error: ValidationError | None = None

    for attempt in range(max_retries + 1):
        completion = _create_with_rate_limit_retry(
            client,
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        raw = completion.choices[0].message.content or ""
        try:
            parsed = response_model.model_validate_json(raw)
            usage_obj = completion.usage
            usage = CallUsage(
                prompt_tokens=getattr(usage_obj, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage_obj, "completion_tokens", 0) or 0,
            )
            if settings is not None:
                CostTracker(settings=settings).record(usage.estimate_cost_usd(model))
            return parsed, usage
        except ValidationError as exc:
            last_error = exc
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"That response failed validation against the required "
                        f"schema: {exc}. Reply again with corrected JSON only."
                    ),
                }
            )

    assert last_error is not None
    raise last_error


def call_structured(
    client: OpenAI,
    model: str,
    prompt: str,
    response_model: type[T],
    max_retries: int = 2,
    return_usage: bool = False,
    settings: Settings | None = None,
) -> T | tuple[T, CallUsage]:
    """Call the chat model and parse its reply into `response_model`.

    Retries up to `max_retries` times if the model's output fails Pydantic
    validation, appending the validation error to the prompt so the model can
    correct itself. With `return_usage=True`, returns `(result, CallUsage)`
    for the call that finally succeeded. Rate-limit (429) responses are
    retried separately, with exponential backoff. When `settings` is given,
    the call's estimated cost is appended to the local daily cost log (see
    guardrails.CostTracker) regardless of `return_usage`, and -- if Langfuse
    is configured -- the call becomes one Langfuse generation span nested in
    whatever span/trace is currently active.
    """
    langfuse_client = get_langfuse_client(settings) if settings is not None else None
    if langfuse_client is None:
        parsed, usage = _call_structured_impl(
            client, model, prompt, response_model, max_retries, settings
        )
        return (parsed, usage) if return_usage else parsed

    with langfuse_client.start_as_current_observation(
        name=f"llm:{model}", as_type="generation", model=model, input=prompt
    ) as generation:
        try:
            parsed, usage = _call_structured_impl(
                client, model, prompt, response_model, max_retries, settings
            )
        except Exception as exc:
            generation.update(level="ERROR", status_message=str(exc))
            raise
        generation.update(
            output=parsed.model_dump(mode="json"),
            usage_details={
                "input": usage.prompt_tokens,
                "output": usage.completion_tokens,
            },
            cost_details={"total": usage.estimate_cost_usd(model)},
        )
        return (parsed, usage) if return_usage else parsed
