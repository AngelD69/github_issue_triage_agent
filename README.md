# GitHub Issue Triage Agent

Reads new GitHub issues, classifies them, searches repo docs/past issues (RAG),
drafts a grounded reply, and requires human approval before anything is posted.
See [SPEC.md](./SPEC.md) for the full project spec, stack, and rules.

LLM provider: [Groq](https://groq.com) via its OpenAI-compatible API.

## Status

Phase 1: full module scaffold (`config`, `schemas`, `llm`, `github_client`,
`rag`, `graph`, `api`, `dashboard`). The LangGraph pipeline runs end-to-end
with typed stub nodes; `llm.py`'s client + structured-output helper are real
and tested (mocked in the test suite), but GitHub/Chroma calls are still
stubs.

## Setup

```bash
make install
cp .env.example .env   # then fill in GROQ_API_KEY etc.
```

(`make install` runs `uv venv`, `uv pip install -e ".[dev]"`, and installs
the pre-commit hooks.)

## Run tests / lint

```bash
make test
make lint
```

## Smoke-test the live LLM

Requires `GROQ_API_KEY` set in `.env`:

```bash
uv run python scripts/smoke_llm.py
```

## Run the API

```bash
make run
```
