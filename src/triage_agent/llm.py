"""OpenAI-compatible client for Groq, plus a structured-output helper.

Keeping the client construction and the retry/validation logic here means no
other module needs to know which provider is behind the OpenAI-compatible API.
"""

from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from triage_agent.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


def get_client(settings: Settings | None = None) -> OpenAI:
    """Return an OpenAI-compatible client pointed at the configured Groq endpoint."""
    settings = settings or get_settings()
    return OpenAI(api_key=settings.groq_api_key, base_url=settings.groq_base_url)


def call_structured(
    client: OpenAI,
    model: str,
    prompt: str,
    response_model: type[T],
    max_retries: int = 2,
) -> T:
    """Call the chat model and parse its reply into `response_model`.

    Retries up to `max_retries` times if the model's output fails Pydantic
    validation, appending the validation error to the prompt so the model can
    correct itself.
    """
    messages = [{"role": "user", "content": prompt}]
    last_error: ValidationError | None = None

    for attempt in range(max_retries + 1):
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        raw = completion.choices[0].message.content or ""
        try:
            return response_model.model_validate_json(raw)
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
