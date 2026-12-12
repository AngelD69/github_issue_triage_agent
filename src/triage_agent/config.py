"""Runtime configuration, loaded from environment variables / .env.

The LLM provider (model name, base URL, API key) lives only here, so swapping
providers means changing config, not code.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"

    github_token: str = ""
    github_repo: str = ""
    eval_repo: str = ""  # falls back to github_repo when unset

    chroma_persist_dir: str = "./data/chroma"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    draft_only: bool = True
    confidence_threshold: float = 0.7
    max_search_retries: int = 2
    max_steps_per_issue: int = 10

    github_webhook_secret: str = ""
    reviewer_api_key: str = ""  # shared secret for GET/POST /drafts*; see api.py
    checkpoint_db_path: str = "./data/checkpoints.sqlite"
    pending_drafts_path: str = "./data/pending_drafts.json"
    max_issue_chars: int = 20_000
    daily_cost_cap_usd: float = 5.0
    cost_log_path: str = "./data/cost_log.jsonl"
    block_list_terms: str = ""  # comma-separated; see guardrails.py


def get_settings() -> Settings:
    """Return a fresh Settings instance read from the current environment."""
    return Settings()
