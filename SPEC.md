# GitHub Issue Triage Agent: Project Spec

## Goal
An agent that reads new GitHub issues from [REPO], classifies them, searches the repo's
docs and past issues (RAG), drafts a grounded reply, and sends it to a human for approval
before anything is posted. The project must be measured with a real evaluation set.

## Stack (fixed)
- Python 3.11+, venv with uv or pip
- LangGraph for the agent flow
- Pydantic v2 for all structured data
- LLM: Grok via xAI's OpenAI-compatible API (base URL https://api.x.ai/v1).
  Model name and base URL live in config only, so the provider can be swapped.
- RAG: Chroma (local) + a local embedding model (sentence-transformers, bge-small)
- GitHub REST API for issues and docs
- FastAPI for the webhook backend
- Streamlit for the review dashboard
- Langfuse for tracing
- pytest for tests
- Free deployment: Hugging Face Spaces and/or Render free tier

## Agent flow
new issue -> classify -> search docs -> grade results
(if weak: rewrite query and retry, max 2) -> write reply with sources
-> confidence check -> human review -> post comment and labels -> log

## Rules for the coding agent
1. Read this file at the start of every task.
2. Make a short plan and wait for my OK before large changes.
3. Work in small steps; keep the project runnable after each step.
4. Never hardcode secrets. Use .env and a committed .env.example.
5. Default mode is DRAFT-ONLY: the agent must never post to GitHub without explicit
   human approval.
6. Every LLM output must be validated with a Pydantic model, with a bounded retry on failure.
7. Add type hints, docstrings, and tests for every module.
8. Cap steps, retries, and token usage per issue.
9. Cache GitHub and embedding calls to save rate limits and credits.
10. Run the tests after every change and tell me the result.
11. Do NOT run git commit or git push. I handle all git commands myself.
12. When unsure, ask me instead of guessing.

## Progress log
(Update this section at the end of each phase with what was done and what is next.)

### Phase 0 — Scaffold (2026-12-11)
- Repo initialized locally, remote set to AngelD69/github_issue_triage_agent.
- Project layout created under `src/triage_agent/` with `config.py`, `models.py`,
  `graph.py`, and stub nodes in `src/triage_agent/nodes/`.
- Pydantic v2 models added for Issue, Classification, RetrievedDoc, GradedResult,
  DraftReply, ConfidenceCheck, ReviewDecision.
- `config.py` reads `.env` via pydantic-settings; Grok model name/base URL are
  config-only values so the LLM provider can be swapped later.
- LangGraph skeleton wired: classify -> search -> grade -> (retry search, max 2)
  -> write -> confidence -> review, each node currently a typed stub (no real
  LLM/GitHub/Chroma calls yet).
- `.env.example` added; no real secrets committed. DRAFT_ONLY defaults to true.
- pytest suite added with one test per stub module; all passing.
- Next: Phase 1 — real `classify` node using the Groq API.

### Phase 1 — Full scaffold + LLM client (2026-12-11)
- **Correction:** LLM provider is Groq (not xAI/Grok as in earlier drafts).
  Base URL `https://api.groq.com/openai/v1`, model configured via `GROQ_MODEL`.
- Renamed `models.py` -> `schemas.py` across the codebase.
- Added stub modules: `llm.py` (real, see below), `github_client.py`,
  `rag.py`, `api.py` (FastAPI, `/health` only), `dashboard.py` (Streamlit
  placeholder).
- Added `eval/` (eval set placeholder, `eval_set.jsonl`) and `scripts/`
  (`smoke_llm.py`, calls the live Groq API once).
- `config.py` rewritten for Groq vars plus `CONFIDENCE_THRESHOLD`.
- `llm.py`: `get_client()` returns an OpenAI-compatible client pointed at
  Groq; `call_structured()` calls the model and validates the JSON reply
  against a given Pydantic model, retrying up to `max_retries` times on
  `ValidationError`.
- `pyproject.toml` deps pinned to exact versions; added `ruff` + `pre-commit`
  as dev deps; added `[tool.ruff]` config.
- Added `Makefile` (install/test/lint/run) and `.pre-commit-config.yaml`
  (ruff + ruff-format hooks), installed into `.git/hooks`.
- `.gitignore` extended: all of `data/` (except `data/chroma/.gitkeep`),
  `*.sqlite`, `*.db`, and `CLAUDE.md` (kept local-only, not committed;
  `SPEC.md` is the committed copy of the same spec).
- `tests/test_llm.py` added: mocks the Groq client (no live network calls in
  the test suite), covers a valid response, a retry-then-success case, and
  exhausting retries.
- All 14 tests pass; `ruff check .` passes clean.
- Next: wire `scripts/smoke_llm.py` against the real Groq API once
  `GROQ_API_KEY` is provided and added to `.env`, then start replacing node
  stubs with real logic (classify first).
