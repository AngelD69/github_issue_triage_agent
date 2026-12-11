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


def get_settings() -> Settings:
    """Return a fresh Settings instance read from the current environment."""
    return Settings()
