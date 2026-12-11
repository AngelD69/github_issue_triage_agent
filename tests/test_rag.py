"""Tests for rag.py against a tiny fixture dataset.

Uses a real (local, on-disk) Chroma client -- no network involved -- plus a
fake, deterministic bag-of-words embedder so these tests don't need to
download the real sentence-transformers model.
"""

import json
import math

import chromadb
import pytest

from triage_agent.config import Settings
from triage_agent.rag import build_index, embed_texts, search_docs, search_similar_issues

DOCS = {
    "README.md": (
        "# Install\n"
        "Run pip install mypkg to install the package.\n\n"
        "# Usage\n"
        "Call mypkg.run() to start the pipeline."
    ),
    "docs/faq.md": ("# FAQ\nQ: How do I reset my password?\nA: Use the reset-password command."),
}

ISSUES = [
    {
        "number": 1,
        "title": "Cannot install package",
        "body": "pip install fails with an error on a fresh machine",
        "html_url": "https://github.com/x/y/issues/1",
    }
]

VOCAB = [
    "install",
    "package",
    "pip",
    "reset",
    "password",
    "usage",
    "run",
    "pipeline",
    "error",
    "fails",
    "cannot",
    "faq",
    "command",
    "mypkg",
]


class FakeEmbedder:
    """Deterministic bag-of-words embedder: no model download, no network."""

    def __init__(self, vocab: list[str] = VOCAB) -> None:
        self.vocab = vocab
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            words = text.lower().split()
            vec = [float(words.count(w)) for w in self.vocab]
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in vec))
                if norm > 0:
                    vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "docs.json").write_text(json.dumps(DOCS), encoding="utf-8")
    (d / "issues.json").write_text(json.dumps(ISSUES), encoding="utf-8")
    return d


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(github_repo="x/y", chroma_persist_dir=str(tmp_path / "chroma"))


@pytest.fixture
def client(tmp_path) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(tmp_path / "chroma"))


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


def test_build_index_indexes_doc_and_issue_chunks(data_dir, settings, client, embedder):
    counts = build_index(data_dir=data_dir, settings=settings, client=client, embedder=embedder)

    assert counts["doc_chunks"] > 0
    assert counts["issue_chunks"] == 1


def test_search_docs_returns_relevant_chunk_with_source_url(data_dir, settings, client, embedder):
    build_index(data_dir=data_dir, settings=settings, client=client, embedder=embedder)

    results = search_docs(
        "install the package", k=2, settings=settings, client=client, embedder=embedder
    )

    assert results
    assert "install" in results[0].text.lower()
    assert results[0].source_url.startswith("https://github.com/x/y/blob/main/README.md")
    assert 0.0 <= results[0].score <= 1.0


def test_search_similar_issues_returns_matching_issue(data_dir, settings, client, embedder):
    build_index(data_dir=data_dir, settings=settings, client=client, embedder=embedder)

    results = search_similar_issues(
        "install package fails with error", k=1, settings=settings, client=client, embedder=embedder
    )

    assert results
    assert results[0].source_url == "https://github.com/x/y/issues/1"


def test_search_returns_empty_list_when_index_not_built(settings, client, embedder):
    results = search_docs("anything", settings=settings, client=client, embedder=embedder)
    assert results == []


def test_embed_texts_uses_cache_and_skips_re_encoding(tmp_path, embedder):
    cache_dir = tmp_path / "embedding_cache"

    first = embed_texts(
        ["install the package"], embedder, model_name="test-model", cache_dir=cache_dir
    )
    second = embed_texts(
        ["install the package"], embedder, model_name="test-model", cache_dir=cache_dir
    )

    assert first == second
    assert embedder.calls == [["install the package"]]  # only encoded once
