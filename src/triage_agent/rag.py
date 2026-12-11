"""Chroma-backed retrieval over repo docs and past issues.

build_index() reads data/docs.json and data/issues.json (written by
scripts/fetch_data.py), chunks and embeds them, and upserts into two Chroma
collections ("docs" and "issues"). search_docs() / search_similar_issues()
embed a query and return the closest RetrievedChunk objects, each carrying
its source URL.

Every function takes optional `client`/`embedder` so callers (and tests) can
inject a fake Chroma client or embedder instead of hitting disk/downloading
a model.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Protocol

import chromadb

from triage_agent.chunking import chunk_markdown
from triage_agent.config import Settings, get_settings
from triage_agent.schemas import DocChunk, RetrievedChunk


class Embedder(Protocol):
    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> Any: ...


class _EmbeddingCache:
    """A tiny disk cache from (model, text) to its embedding vector."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def get(self, key: str) -> list[float] | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, key: str, vector: list[float]) -> None:
        self._path(key).write_text(json.dumps(vector), encoding="utf-8")


def get_chroma_client(settings: Settings | None = None) -> chromadb.ClientAPI:
    """Return a persistent Chroma client at the configured data directory."""
    settings = settings or get_settings()
    return chromadb.PersistentClient(path=settings.chroma_persist_dir)


def get_embedder(settings: Settings | None = None) -> Embedder:
    """Return the configured local sentence-transformers embedding model."""
    from sentence_transformers import SentenceTransformer

    settings = settings or get_settings()
    return SentenceTransformer(settings.embedding_model)


def embed_texts(
    texts: list[str],
    embedder: Embedder,
    model_name: str,
    cache_dir: Path | None = None,
) -> list[list[float]]:
    """Embed `texts`, reusing cached vectors for text already embedded before."""
    cache = _EmbeddingCache(cache_dir or Path("data") / "embedding_cache")

    results: list[list[float] | None] = [None] * len(texts)
    missing_idx: list[int] = []
    missing_texts: list[str] = []

    for i, text in enumerate(texts):
        cached = cache.get(f"{model_name}:{text}")
        if cached is not None:
            results[i] = cached
        else:
            missing_idx.append(i)
            missing_texts.append(text)

    if missing_texts:
        vectors = embedder.encode(missing_texts, normalize_embeddings=True)
        for idx, text, vector in zip(missing_idx, missing_texts, vectors, strict=True):
            vec_list = [float(v) for v in vector]
            cache.set(f"{model_name}:{text}", vec_list)
            results[idx] = vec_list

    return results  # type: ignore[return-value]


def _doc_url(repo: str, file_path: str, branch: str = "main") -> str:
    if not repo:
        return file_path
    return f"https://github.com/{repo}/blob/{branch}/{file_path}"


def _get_or_create_collection(client: chromadb.ClientAPI, name: str):
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def _index_chunks(
    client: chromadb.ClientAPI,
    collection_name: str,
    chunks: list[DocChunk],
    embedder: Embedder,
    settings: Settings,
) -> None:
    if not chunks:
        return

    collection = _get_or_create_collection(client, collection_name)
    texts = [chunk.text for chunk in chunks]
    vectors = embed_texts(texts, embedder, model_name=settings.embedding_model)
    ids = [f"{chunk.file_path}::{i}" for i, chunk in enumerate(chunks)]
    metadatas = [
        {"file_path": chunk.file_path, "heading": chunk.heading, "url": chunk.url}
        for chunk in chunks
    ]
    collection.upsert(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)


def build_index(
    data_dir: Path = Path("data"),
    settings: Settings | None = None,
    client: chromadb.ClientAPI | None = None,
    embedder: Embedder | None = None,
) -> dict[str, int]:
    """Build/rebuild the Chroma index from data_dir/docs.json and issues.json."""
    settings = settings or get_settings()
    client = client or get_chroma_client(settings)
    embedder = embedder or get_embedder(settings)

    docs_path = data_dir / "docs.json"
    issues_path = data_dir / "issues.json"
    docs: dict[str, str] = (
        json.loads(docs_path.read_text(encoding="utf-8")) if docs_path.exists() else {}
    )
    issues: list[dict[str, Any]] = (
        json.loads(issues_path.read_text(encoding="utf-8")) if issues_path.exists() else []
    )

    doc_chunks: list[DocChunk] = []
    for file_path, text in docs.items():
        base_url = _doc_url(settings.github_repo, file_path)
        doc_chunks.extend(chunk_markdown(text, file_path=file_path, base_url=base_url))
    _index_chunks(client, "docs", doc_chunks, embedder, settings)

    issue_chunks = [
        DocChunk(
            text=f"{issue['title']}\n\n{issue.get('body') or ''}",
            file_path=f"issue-{issue['number']}",
            heading=issue["title"],
            url=issue.get("html_url", ""),
        )
        for issue in issues
    ]
    _index_chunks(client, "issues", issue_chunks, embedder, settings)

    return {"doc_chunks": len(doc_chunks), "issue_chunks": len(issue_chunks)}


def _search(
    query: str,
    collection_name: str,
    k: int,
    settings: Settings | None,
    client: chromadb.ClientAPI | None,
    embedder: Embedder | None,
) -> list[RetrievedChunk]:
    settings = settings or get_settings()
    client = client or get_chroma_client(settings)
    embedder = embedder or get_embedder(settings)

    collection = _get_or_create_collection(client, collection_name)
    if collection.count() == 0:
        return []

    [vector] = embed_texts([query], embedder, model_name=settings.embedding_model)
    result = collection.query(query_embeddings=[vector], n_results=min(k, collection.count()))

    chunks = []
    for text, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
    ):
        score = max(0.0, min(1.0, 1.0 - distance))
        chunks.append(RetrievedChunk(text=text, source_url=metadata.get("url", ""), score=score))
    return chunks


def search_docs(
    query: str,
    k: int = 5,
    settings: Settings | None = None,
    client: chromadb.ClientAPI | None = None,
    embedder: Embedder | None = None,
) -> list[RetrievedChunk]:
    """Return the `k` doc chunks most similar to `query`."""
    return _search(query, "docs", k, settings, client, embedder)


def search_similar_issues(
    query: str,
    k: int = 5,
    settings: Settings | None = None,
    client: chromadb.ClientAPI | None = None,
    embedder: Embedder | None = None,
) -> list[RetrievedChunk]:
    """Return the `k` past issues most similar to `query`."""
    return _search(query, "issues", k, settings, client, embedder)
