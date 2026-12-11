"""Chroma-backed retrieval over repo docs and past issues.

Stub for Phase 1 scaffold: defines where the Chroma client/collection will
live. Real ingestion and query logic lands in a later phase.
"""

import chromadb

from triage_agent.config import Settings, get_settings


def get_chroma_client(settings: Settings | None = None) -> chromadb.ClientAPI:
    """Return a persistent Chroma client at the configured data directory."""
    settings = settings or get_settings()
    return chromadb.PersistentClient(path=settings.chroma_persist_dir)
