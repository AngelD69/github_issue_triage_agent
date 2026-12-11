"""Smoke-tests the live Groq API: one call, parsed into a Pydantic model.

Requires GROQ_API_KEY in .env. Run with: uv run python scripts/smoke_llm.py
"""

from triage_agent.config import get_settings
from triage_agent.llm import call_structured, get_client
from triage_agent.schemas import Classification

PROMPT = """Classify this GitHub issue. Respond with JSON matching this schema:
{"category": "bug" | "feature_request" | "question" | "documentation" | "other",
 "priority": integer 1-5, "reasoning": string}

Title: App crashes on startup
Body: Running on Windows 11, the app crashes immediately after launch.
"""


def main() -> None:
    settings = get_settings()
    client = get_client(settings)
    result = call_structured(
        client=client,
        model=settings.groq_model,
        prompt=PROMPT,
        response_model=Classification,
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
