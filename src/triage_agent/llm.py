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

T = TypeVar("T", bound=BaseModel)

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
    """Return an OpenAI-compatible client pointed at the configured Groq endpoint."""
    settings = settings or get_settings()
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
    guardrails.CostTracker) regardless of `return_usage`.
    """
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
            if not return_usage:
                return parsed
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
