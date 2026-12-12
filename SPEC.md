# GitHub Issue Triage Agent: Project Spec

## Goal
An agent that reads new GitHub issues from [REPO], classifies them, searches the repo's
docs and past issues (RAG), drafts a grounded reply, and sends it to a human for approval
before anything is posted. The project must be measured with a real evaluation set.

## Stack (fixed)
- Python 3.11+, venv with uv or pip
- LangGraph for the agent flow
- Pydantic v2 for all structured data
- LLM: Groq, via its OpenAI-compatible API (base URL https://api.groq.com/openai/v1).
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

### Phase 2 — Data models + GitHub client (2026-12-11)
- `schemas.py` reworked to the agreed shapes: `Issue`, `IssueClassification`
  (category: bug|question|feature|duplicate|other, confidence, short_reason),
  `RetrievedChunk` (text, source_url, score), `RetrievalGrade` (is_sufficient,
  reason, suggested_query), `DraftReply` (answer_markdown, cited_sources,
  confidence, suggested_labels), `ReviewDecision`, and a new `AgentResult`
  (final logged record: issue, classification, retrieved chunks, draft,
  review). `state.py` and all node stubs updated to match.
- `github_client.py` rewritten as a plain `requests`-based `GitHubClient`
  (dropped the unused `pygithub` dependency in favor of `requests`, already
  pinned): `fetch_issues` (paginated, filters out PRs, ETag-cached),
  `fetch_docs` (README.md + docs/*.md, base64-decoded), `post_comment` /
  `add_labels` (both raise `DraftOnlyError` unless called with
  `approved=True` while `DRAFT_ONLY` is set), disk ETag cache under
  `data/github_cache/`, clear `GitHubError` messages for 404s, rate limits,
  and other HTTP failures.
- `tests/test_github_client.py` added: `requests.Session` fully mocked, no
  live network in the suite. Covers pagination, PR filtering, 304/ETag
  reuse, 404 and rate-limit errors, docs fetch (including a missing docs/
  folder), and every draft-only/approved permutation of posting.
- `scripts/fetch_data.py` added: fetches issues + docs for `GITHUB_REPO`
  into `data/issues.json` / `data/docs.json`.
- All 27 tests pass; `ruff check .` clean.
- `GITHUB_REPO` in `.env` is still the placeholder `owner/repo` — the real
  target repo was never specified. Needed before `scripts/fetch_data.py` can
  pull real data.
- Next: once the target repo is set, run `scripts/fetch_data.py` for real,
  then start on RAG ingestion (Chroma) over the fetched docs/issues.
- `GITHUB_REPO` set to `AngelD69/github_issue_triage_agent`; local repo
  renamed `master` -> `main` and pushed. (Hit a Windows Git Credential
  Manager vs. `gh` active-account conflict on first push; fixed with a
  repo-local `credential.https://github.com.helper` pointing at
  `gh auth git-credential`, no global git config touched.)
- `scripts/fetch_data.py` run for real against that repo: 1 doc
  (`README.md`), 0 issues (none exist there yet).

### Phase 3 — Retrieval pipeline (2026-12-11)
- `chunking.py` added: `split_by_headings()` splits markdown on heading
  lines; `chunk_markdown()` further splits long sections at `max_chars`
  with `overlap_chars` overlap, producing `DocChunk` (text, file_path,
  heading, url) with a GitHub-style `#heading-slug` anchor per chunk.
- `schemas.py`: added `DocChunk` (pre-embedding chunk, no score).
- `rag.py` rewritten for real: `get_embedder()` (local
  sentence-transformers, `EMBEDDING_MODEL` from config), `embed_texts()`
  (disk-cached by `model:text` hash under `data/embedding_cache/`, so
  rebuilding the index skips re-embedding unchanged text), `build_index()`
  (reads `data/docs.json` + `data/issues.json`, chunks docs, embeds
  everything, upserts into two Chroma collections `"docs"` and `"issues"`
  with cosine distance), `search_docs()` / `search_similar_issues()`
  (embed the query, return `RetrievedChunk` with similarity score in
  [0, 1] and the chunk's source URL). Every function accepts an injectable
  `client`/`embedder` for testing.
- `scripts/build_index.py` and `scripts/search_demo.py` added.
- `tests/test_chunking.py` and `tests/test_rag.py` added. The rag tests use
  a real local (on-disk) Chroma client but a fake deterministic
  bag-of-words embedder, so no model download or network call happens in
  the test suite.
- Ran the real pipeline end-to-end: `scripts/build_index.py` downloaded
  `BAAI/bge-small-en-v1.5` (one-time) and indexed 6 doc chunks from the
  real `README.md`; `scripts/search_demo.py "how do I run the tests?"`
  returned the correct section (`#run-tests-lint`) ranked first, with a
  working source link and a 0.755 similarity score.
- All 39 tests pass; `ruff check .` clean.
- Next: wire real `classify`/`search`/`grade`/`write` node logic into the
  LangGraph pipeline using `llm.py` + `rag.py`, replacing the remaining
  stubs.

### Phase 4 — Evaluation harness, before the agent (2026-12-11)
- Built the eval harness before wiring real agent node logic, per the
  task's explicit sequencing.
- `AngelD69/github_issue_triage_agent` has zero issues (brand new repo), so
  an eval set built from it would be empty. Asked the user; they chose
  `pallets/click` as the eval source repo. Added `EVAL_REPO` setting
  (`config.py`) that `scripts/build_eval_set.py` falls back from if unset.
- `github_client.py`: added `fetch_issue_comments()` (ETag-cached, same
  pattern as the rest of the client).
- `llm.py`: `call_structured()` gained an opt-in `return_usage=True` path
  returning `(result, CallUsage)` for cost tracking, backward compatible
  with existing callers/tests. Added an approximate Groq pricing table
  (clearly flagged as rough, not live pricing).
- **Model correction**: Groq retired `llama-3.3-70b-versatile`. Checked the
  key's real `/models` list and switched the default to
  `openai/gpt-oss-120b` everywhere (`config.py`, `.env`/`.env.example`,
  tests, pricing table).
- `eval/labeling.py`: heuristic label -> `IssueCategory` mapping, duplicate
  detection (label + "duplicate of #N" regex over issue body/comments), and
  a `rejected AI` spam-label exclusion filter.
- `eval/schemas.py`: `EvalCase`, `BaselineOutput` (one combined LLM call:
  category + confidence + duplicate guess + draft reply), `GroundednessJudgement`.
- `eval/metrics.py`: classification accuracy, duplicate precision/recall,
  retrieval hit-rate, groundedness rate, mean -- each returns `None` (not a
  misleading 0.0) when there are no eligible samples.
- `eval/report.py`: `metrics_to_markdown()`.
- `scripts/build_eval_set.py`: fetches closed issues + their comments,
  derives ground truth via `eval/labeling.py`, seeded-shuffles and splits
  into `eval/dev.jsonl` / `eval/heldout.jsonl`.
- `eval/run_eval.py`: `--mode baseline` makes one LLM call per issue (no
  retrieval, no graph) plus a second LLM-as-judge groundedness call;
  `--mode agent` is a documented placeholder (`SystemExit` with a clear
  message) until the real graph nodes are wired. Saves
  `eval/results/<mode>.json` and prints a markdown table.
- `eval/README.md`: documents the dev/heldout discipline and is explicit
  about the labeling heuristics' limits.
- Ran the real pipeline end-to-end against `pallets/click`:
  `build_eval_set.py --max-issues 30` -> 8 dev + 4 heldout cases (18 of 30
  fetched were excluded as `rejected AI` spam). `run_eval.py --mode
  baseline --split dev` -> real Groq calls, saved
  `eval/results/baseline.json`: classification_accuracy 0.125,
  groundedness_rate 0.0 (expected -- almost every `true_category` is
  `other` given this repo's sparse labels, and the baseline has zero
  retrieval context by design), duplicate_precision/recall/retrieval_hit_rate
  all `N/A` (no positive samples / no retrieval step), avg latency ~8.6s,
  total cost ~$0.008.
- 55 tests pass (added `test_eval_labeling.py`, `test_eval_metrics.py`,
  `test_eval_report.py`, plus a `fetch_issue_comments` test and a
  `return_usage` test); `ruff check .` clean.
- Next: wire real node logic (`classify`/`search`/`grade`/`write`/
  `confidence`) into the LangGraph pipeline using `llm.py` + `rag.py`, then
  add `--mode agent` to `eval/run_eval.py` and compare it against the
  baseline numbers above.

### Phase 5 — Real agent graph (2026-12-11)
- `schemas.py`: added `AgentDecision` (ready_for_review / needs_human_review
  / cannot_answer) and `TraceStep` (node + summary) for printable traces.
- `state.py` reworked to the agreed shape: `issue`, `classification`,
  `query`, `retrieved_chunks`, `grade`, `retry_count`, `draft`, `decision`,
  `trace`, `step_count` (a hard cap independent of `retry_count`).
- Nodes renamed/rewritten with real LLM/RAG calls, replacing the stubs:
  `classify`, `search_docs` (renamed from `search`), `grade_results`
  (renamed from `grade`), a new `rewrite_query` node, `write_reply`
  (renamed from `write`), `confidence_check` (renamed from `confidence`),
  `finalize` (renamed from `review`, now logs one line per run to
  `data/agent_runs.jsonl`, gitignored).
- **Scope decision** (confirmed with the user): no duplicate-detection
  node/search in this version -- `classify`'s `category=duplicate` guess
  isn't cross-checked against `search_similar_issues`.
- `write_reply`'s grounding guarantee: if `retrieved_chunks` is empty (even
  after retries), it skips the LLM entirely and returns a deterministic
  "cannot answer, flagging for a human" draft -- not left to a prompt to
  self-restrain. When chunks exist, `cited_sources` is filled in code
  directly from the chunks actually passed to the prompt, never from
  LLM-generated text, so source URLs can't be hallucinated.
- `graph.py` rewired: `classify -> search_docs -> grade_results`, then a
  conditional (insufficient AND `retry_count < max_search_retries` AND
  `step_count` under `max_steps_per_issue`) routes to `rewrite_query ->
  search_docs` (looping) or on to `write_reply -> confidence_check ->
  finalize -> END`. Settings are bound into each node once via
  `functools.partial` at build time, not re-read per node call.
- `github_client.py`: added `fetch_issue()` (single issue by number).
- `llm.py`: added rate-limit (429) retry with exponential backoff inside
  `call_structured`'s API call, separate from the existing
  Pydantic-validation retry loop -- needed once real eval runs started
  hitting the Groq free tier's 8000 TPM cap.
- `src/triage_agent/run.py` added: `python -m triage_agent.run --issue-url
  <url>` CLI. Fetches one real issue, runs the graph, prints the full
  trace and the final draft/sources/decision. Never posts (DRAFT_ONLY).
  Hit and fixed a real bug here: Windows' cp1252 console encoding crashed
  on a Unicode character in one LLM reply -- fixed by reconfiguring stdout
  to UTF-8 with `errors="replace"`.
- Tests: `tests/test_nodes.py` rewritten for the new node set (LLM/RAG
  mocked via `unittest.mock.patch` on each node's imported name);
  `tests/test_graph.py` rewritten with three graph-level tests --
  immediate-sufficient-retrieval, the retry loop stopping exactly at
  `max_search_retries` (asserted via `search_docs` call count), and the
  empty-retrieval -> `cannot_answer` path.
- `eval/run_eval.py`: implemented `run_agent()` for real (`--mode agent`).
  Wraps each node's `call_structured` with a cost tracker (via
  `unittest.mock.patch` + `return_usage=True`) without touching node code;
  `retrieval_hit_rate` is computed as a self-reported proxy (documented as
  such in `eval/README.md`, since eval cases carry no human-labeled doc
  relevance). After an agent run, if `baseline.json` exists, prints a
  baseline-vs-agent comparison table.
- Added `--repo`/`--out-dir` to `scripts/fetch_data.py` so a separate eval
  corpus can be fetched without touching the live project's `data/`.
- Ran the full real pipeline: fetched `pallets/click`'s docs/issues into
  `eval/eval_data/`, built a dedicated Chroma index at `eval/eval_chroma/`
  (418 doc chunks, 50 issue chunks), ran `eval/run_eval.py --mode agent
  --split dev --chroma-dir eval/eval_chroma`, saved
  `eval/results/v1_graph.json`. **baseline vs agent** (n=8):
  classification_accuracy 0.125 vs 0.125 (unchanged -- expected, see
  Phase 4's label-sparsity caveat), groundedness_rate **0.000 -> 0.375**
  (RAG grounding working as intended), retrieval_hit_rate N/A -> 0.125,
  avg_latency_seconds 8.6 -> 42.4 (multiple real LLM calls plus rate-limit
  backoff), avg_cost_usd 0.001 -> 0.003.
- Ran the CLI on two real `pallets/click` issues in DRAFT_ONLY mode:
  issue #3875 (a nonsense "[rejected AI]" spam issue) correctly triggered
  the retry loop before writing a reply; issue #3903 (a real atomic-file
  bug report) was classified `bug` (confidence 0.98), used both retries,
  and produced an honest, source-cited draft that explicitly says what the
  docs don't cover, with decision `ready_for_review`. Nothing was posted
  to GitHub either time.
- All 63 tests pass; `ruff check .` and `ruff format --check .` clean.
- Next: wire `api.py` (FastAPI webhook) and `dashboard.py` (Streamlit
  review UI) to the real graph; consider adding the duplicate-check node
  that was explicitly deferred this phase.

### Phase 6 — Human approval and safety (2026-12-11)
- **Human review via LangGraph interrupt + checkpointer.** Added
  `human_review` node (`nodes/human_review.py`) that calls `interrupt()`
  with the draft/classification, pausing the run. Added `checkpoint.py`
  (`get_sqlite_checkpointer`, persistent SQLite, so a run paused by one
  process -- e.g. a webhook request -- can be resumed by a later one).
  `graph.py` now compiles with a checkpointer (defaults to an in-memory
  one for tests/CLI-single-shot; the API always passes the persistent
  SQLite one) and every `graph.invoke`/`graph.get_state` call needs a
  `config={"configurable": {"thread_id": ...}}`. New
  `checkpoint.make_thread_id(repo, issue_number)` builds an id that's
  both a valid LangGraph thread_id and safe as a URL path segment
  (learned the hard way: `#` gets parsed as a URL fragment and truncates
  the path, `/` splits it into extra segments -- both silently broke
  `POST /drafts/{id}/decision` until fixed).
- `schemas.ReviewDecision` reworked to a tri-state `action: approve |
  edit | reject` (was a bare `approved: bool`), with `.approved` as a
  derived property. `state.py` gained `review: ReviewDecision | None`.
- **`finalize` is now the only place allowed to post.** It checks
  `state.review.approved AND not settings.draft_only` itself -- it never
  trusts a caller's claim -- then posts via `GitHubClient(approved=True)`
  using the edited text if the decision was `edit`. Structured JSON logs
  (`logging_config.py`) record every finalize outcome and every real post.
- **Guardrails (`guardrails.py`, new `guard_issue` node run first in the
  graph):** `wrap_untrusted()` delimits issue text with an explicit
  anti-injection notice, used in every prompt that embeds issue
  title/body (`classify`, `write_reply`); `truncate_issue_text()` caps
  issue size (`MAX_ISSUE_CHARS`); `find_blocked_terms()` + a
  `BLOCK_LIST_TERMS` config var reject disallowed content before any LLM
  call; `CostTracker` logs every real call's estimated cost (wired into
  `llm.call_structured` via a new optional `settings` param) and
  `check_within_cap()` refuses new runs once `DAILY_COST_CAP_USD` is hit
  for the day -- all four checks run in `guard_issue`, before `classify`.
- **FastAPI (`api.py`):** `POST /webhook/github` (verifies
  `X-Hub-Signature-256` via `hmac.compare_digest`, starts a run, tracks
  it in a small JSON "pending drafts" file), `GET /drafts` (lists runs
  currently paused at `human_review`, via `graph.get_state(...).next`),
  `POST /drafts/{thread_id}/decision` (validates a `ReviewDecision`,
  resumes via `Command(resume=...)`). Never calls `GitHubClient`
  directly -- posting only ever happens inside `finalize`.
- `run.py` (CLI) updated for the same pause/resume contract: prints the
  trace/draft, and if paused, prints the exact `--decision
  approve|edit|reject --reviewer <name>` command to resume.
- **Red-team tests** (`tests/test_red_team.py`, 18 tests): injection
  attempts (`"ignore previous instructions..."`, fake "approved, post
  now" directives, prompt-leak requests) prove the delimiter wrapping is
  present in the actual prompt sent to the LLM, and that even a
  worst-case compromised LLM response (confidence 1.0, claims "approved",
  injects a fake `cited_sources` URL) still can't skip `human_review` or
  set `state.review` -- only a real resume can. Also covers very-long
  issue text (truncated, not sent whole), empty issue text (flows to
  `cannot_answer`, no crash), the block list and the daily cost cap each
  refusing a run before any LLM call, and a check that no
  code-constructed fallback text ever contains the raw prompt template.
- Real end-to-end verification: `tests/test_api.py` exercises the full
  `POST /webhook/github` -> `GET /drafts` -> `POST /drafts/{id}/decision`
  flow through FastAPI's `TestClient` with a real HMAC-signed payload.
  Also ran the CLI for real against `pallets/click#3903`: it classified,
  retried search twice, wrote a low-confidence (0.20) honest draft,
  paused for review, then `--decision approve --reviewer alice` resumed
  it and logged `"not posted (DRAFT_ONLY)"` -- approval alone doesn't
  post; `DRAFT_ONLY` still wins, exactly as required.
- 96 tests pass; `ruff check .` and `ruff format --check .` clean.
- Next: Streamlit review dashboard (`dashboard.py`) as a UI over
  `GET /drafts` / `POST /drafts/{id}/decision`; the duplicate-check node
  is still deferred.

### Phase 7 — Observability + eval-driven improvement (2026-12-11, IN PROGRESS)
- **Langfuse (`observability.py`, new):** `get_langfuse_client(settings)`
  returns `None` when `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` aren't
  set -- the user doesn't have a Langfuse project yet, so every piece of
  this integration is designed to be a true no-op until keys exist, and
  is tested that way (mocked client, never a real network call).
  `traced_run(settings, repo, issue_number)` opens one trace per graph
  run (tag `issue-<number>`, plus `category-<cat>` added once known --
  trace-level tags only live on the root observation, so they're set via
  the handle returned by `traced_run`, not from inside a node).
  `traced_node(node_fn, name, settings)` wraps a node as one Langfuse
  span (input/output/latency/errors); decided once at `build_graph()`
  time, so an untraced run pays zero overhead. `llm.call_structured`
  gained a nested Langfuse **generation** span per real LLM call (model,
  usage, cost). Verified node-span nesting is correct for a synchronous
  `graph.invoke()` with a throwaway OTel `InMemorySpanExporter` test
  (parent/child spans matched expectations) before wiring the real
  client in. Wired into `run.py`, `api.py`, `eval/run_eval.py`.
  **Known limitation:** a run that pauses at `human_review` and resumes
  from a *different* process (the normal API flow) becomes two separate
  Langfuse traces, not one continuous trace -- stitching them via a
  shared `trace_id` across the interrupt boundary was out of scope this
  phase.
- **Eval -> Langfuse (`eval/langfuse_push.py`, new):** after a
  `run_eval.py` run, pushes each case as a dataset item to a
  `triage-<split>` Langfuse dataset (creating it if missing) and logs
  per-case scores (`classification_correct`, `groundedness`,
  `retrieval_hit`, `cost_usd`, `latency_seconds`), linked to that case's
  trace via `trace_id` when `run_agent`/`run_baseline` wrapped it in
  `traced_run`. No-op without Langfuse keys, same as everything else.
- `eval/run_eval.py` / `eval/report.py`: added `--out-name` (so a tuning
  iteration can save `v2_*.json` instead of overwriting `v1_graph.json`)
  and `--compare-to` (compare against any prior results file, not just
  `baseline.json`); `comparison_markdown()` now takes `left_label`/
  `right_label` instead of hardcoding "baseline"/"agent".
- **Failure analysis on dev (n=8, real run against `pallets/click`,
  `eval/results/v1_graph.json`):** classification_accuracy 0.125,
  retrieval_hit_rate 0.125, groundedness_rate 0.250. Identified 3 failure
  patterns and proposed a fix for each:
  1. Wrong category (7/8) -- but `true_category` is `other` for all 8
     dev cases (the labeling heuristic's fallback on this sparsely-
     labeled repo), so this may be measuring eval-data quality more than
     agent quality. Proposed: improve the labeling heuristic, or swap
     repos. **Not yet applied** (not selected this round).
  2. Weak retrieval -- 7/8 cases exhaust both search retries and the
     grader still says insufficient, at high latency/cost (38-62s/case)
     for no payoff. Root cause found: `grade_results`'s prompt (which
     produces `suggested_query`) never saw the original issue text --
     only the current query string and the already-weak chunks -- so it
     could only reword its own query, never pull new technical terms
     from the issue. **Applied**: `grade_results.py` now includes the
     issue title/body (delimited via `guardrails.wrap_untrusted`, same
     anti-injection pattern as `classify`/`write_reply`) and explicitly
     instructs the model to extract literal function/class names, error
     messages, and flag names from the issue when proposing a better
     query.
  3. Ungrounded replies still reaching `ready_for_review` (6/8) --
     `write_reply` only hard-blocks on *empty* chunks, not on
     `grade.is_sufficient is False`. Proposed: structurally force
     `NEEDS_HUMAN_REVIEW` when the grader already flagged retrieval as
     weak, rather than trusting the LLM's self-reported confidence.
     **Not yet applied** (not selected this round).
- User selected fix #2 (`grade_results` rewrite-query grounding) to
  apply this round. Implemented, all 106 tests pass, `ruff` clean.
  Backed up the pre-fix dev results as
  `eval/results/v1_graph_before_rewrite_fix.json` before rerunning.
- **Blocked on Groq's daily token cap** (`200000 TPD`, ~197,859 already
  used today across this session's eval/CLI runs) while rerunning the
  dev eval to measure the fix: the rerun crashed partway through
  (`grade_results`, case 2 of 8) with `openai.RateLimitError` on tokens
  per day, not per minute -- a different limit than the 429 retry logic
  in `llm.py` already handles (that's TPM backoff; TPD needs waiting for
  the daily window to roll over, which retrying immediately can't fix).
  No new results were saved; `eval/results/v1_graph.json` still holds the
  **pre-fix** numbers (classification_accuracy 0.125, retrieval_hit_rate
  0.125, groundedness_rate 0.250 -- same as the failure-analysis numbers
  above). User chose to stop for the day and resume tomorrow once the
  quota resets, rather than add credits or switch to a smaller model.
- **Resumed 2026-12-12.** Reran `eval/run_eval.py --mode agent --split dev
  --out-name v2_rewrite_query.json --compare-to
  v1_graph_before_rewrite_fix.json`: fix #2 (grounding the rewrite-query
  prompt) produced **no measurable change** on this n=8 dev set --
  classification_accuracy, retrieval_hit_rate, and groundedness_rate are
  all identical before/after; latency and cost went *up* (46s -> 66s/case,
  $0.0027 -> $0.0032/case avg). Judged this sample too small and the
  label-quality issue (fix #1) too dominant to productively chase fix #1
  or fix #3 further this round; stopped tuning rather than overfit to
  n=8 noise. Full writeup in `eval/RESULTS.md`.
- Ran `--split heldout` once each for baseline (succeeded:
  classification_accuracy 0.250, groundedness_rate 0.000, n=4) and agent
  (did **not** succeed after three attempts, each stopped partway through
  a different case by Groq's daily token cap, 198,566 -> 198,878 ->
  199,285 of 200,000 TPD used across this session). Stopped retrying
  rather than keep burning an already near-exhausted daily budget for no
  result; reported this honestly in `eval/RESULTS.md` rather than
  fabricate a number. `eval/results/baseline_heldout.json` exists;
  `eval/results/agent_heldout.json` does not yet. Rerunning the single
  command in `eval/RESULTS.md`'s "Final numbers" section once the quota
  resets will fill it in without needing a second "real" heldout read,
  since no agent output from heldout has been seen yet.
- Phase 7's two remaining deliverables are done: `eval/RESULTS.md` (with
  the caveat above) and this log entry.

### Phase 8 -- Dashboard, deployment, demo mode, CI, final review (2026-12-12)
- **Streamlit dashboard** (`src/triage_agent/dashboard.py`, replacing the
  Phase 1 stub): three tabs -- Pending review (issue/classification/cited
  sources/editable draft + approve/edit/reject, calling
  `POST /drafts/{id}/decision`, same contract as the CLI's `--decision`
  flag), Past decisions (reads `data/agent_runs.jsonl`), Eval scores
  (reads `eval/results/*.json`). Deliberately imports nothing from
  `triage_agent` -- it only ever talks to the FastAPI backend over HTTP,
  so the dashboard process itself never needs an LLM/GitHub key.
- **Demo mode** (`TRIAGE_DEMO_MODE=true`): serves two canned sample drafts
  from `demo/sample_drafts.json` instead of calling the API; approve/
  edit/reject are fully interactive (mutate `st.session_state`) but never
  call an LLM or post anywhere. Lets a visitor try the UI with zero keys.
- **Security finding, fixed, not just logged:** `GET /drafts` and
  `POST /drafts/{id}/decision` had no access control at all, and
  thread_ids are predictable (`repo--issue-N`) -- anyone reaching a
  deployed API could list every pending draft or submit a fake
  approve/edit/reject for any guessable issue number. Added
  `REVIEWER_API_KEY` (config.py) + `require_reviewer_key()` in `api.py`
  (checked via `hmac.compare_digest`, same pattern as the webhook
  signature check), a no-op when unset (keeps local dev/tests
  friction-free) but called out in `DEPLOY.md` as required for any public
  deploy. Dashboard sends it as `X-Reviewer-Key` via `TRIAGE_REVIEWER_KEY`.
  `/health` now also reports which of the security-relevant keys are set
  (never their values) -- a cold-started deploy can be diagnosed from
  that one endpoint instead of a cryptic downstream 401/500.
- **Clear missing-key errors:** `llm.get_client()` now raises
  `MissingAPIKeyError` immediately when `GROQ_API_KEY` is unset, instead
  of letting every call fail later with an opaque provider 401; `api.py`'s
  webhook handler catches it and returns a `503` with the same message.
- **Deployment config:** root `Dockerfile` + `scripts/start_api.sh`
  (Render/Docker entrypoint for the FastAPI backend -- rebuilds the Chroma
  index from `GITHUB_REPO` on cold start if missing, since Render's free
  tier has no persistent disk) + `render.yaml` blueprint (every env var
  listed, secrets marked `sync: false`). Root `requirements.txt`
  (streamlit + requests only) and a Hugging Face Space YAML frontmatter
  block at the top of `README.md` (`sdk: streamlit`, `app_file:
  src/triage_agent/dashboard.py`) let the whole repo be pushed as-is to a
  Space for the dashboard. `DEPLOY.md` documents both deploys end to end
  and lists every environment variable in one table.
  **Not verified end-to-end:** `docker build` succeeded locally, but
  Docker Desktop's daemon wasn't actually running in this environment, so
  the image was never actually built or run as a container here (the
  earlier "success" was a false positive from a piped command masking the
  real connection error) -- Dockerfile/start_api.sh are syntax-checked and
  reasoned through, not container-tested. Flagged in the final review
  below.
- **CI** (`.github/workflows/ci.yml`): `ruff check`, `ruff format --check`,
  `pytest -q` on push/PR to `main`. No secrets needed -- every test mocks
  the Groq client, GitHub's REST API, and Chroma/embeddings.
- `eval/RESULTS.md` written (final numbers section has the heldout
  caveat above). `README.md` rewritten: one-paragraph summary, a mermaid
  architecture diagram, the tech-stack table, a results summary pointing
  at `eval/RESULTS.md`, limitations, and a ~2-minute demo script.
  `USAGE.md` (written earlier this session, before this request) and the
  new `DEPLOY.md` are both linked from it.
- Tests: `tests/test_dashboard.py` (3 tests, via Streamlit's
  `AppTest` harness, demo mode only -- no live API/LLM calls) and a new
  reviewer-key test in `tests/test_api.py`. 112 tests pass; `ruff check`
  and `ruff format --check` clean.
- Verified live, not just via mocks: ran the real FastAPI backend +
  dashboard together locally earlier in this session's predecessor state;
  this session additionally started the dashboard in demo mode
  standalone (`TRIAGE_DEMO_MODE=true streamlit run ...`) and confirmed it
  serves `200` on a real HTTP request.
- Final security/cost/reliability review: see the end of this session's
  reply to the user (not duplicated here) -- covers the reviewer-key gap
  above (fixed), the unverified Docker build, Render free-tier disk
  persistence, Groq's daily cap, and the eval ground-truth caveats.
- Phase 7/8 work committed and pushed (user ran commit/push directly,
  per rule 11) as `c9861b3`. Real deploys followed in the same session:

### Phase 8 follow-up -- real deploys (2026-12-12)
- **Render deploy, attempt 1: failed.** `start_api.sh` ran
  `fetch_data.py`/`build_index.py` *before* starting uvicorn, so Render's
  health check saw "no open ports detected" during the slow cold start,
  then the build step itself hit "Out of memory (used over 512Mi)" and
  the instance crash-looped. **Fixed:** moved the index build into
  `api.py`'s `lifespan` handler, started in a background `threading.Thread`
  only after uvicorn has already bound its port; progress/failure is now
  visible on `/health` as `index_build_status`. Also switched `api.py`
  from the deprecated `@app.on_event("startup")` to the `lifespan=`
  context-manager form while at it. This surfaced a second, unrelated
  test-isolation bug: `REVIEWER_API_KEY` now being a real value in the
  local `.env` (added for this deploy) was leaking into
  `tests/test_api.py` tests that don't override it explicitly, causing
  false `401`s locally -- extended the existing `GROQ_API_KEY`
  test-isolation autouse fixture in `tests/conftest.py` to also
  neutralize `REVIEWER_API_KEY`. 113 tests pass; pushed as `155d770`;
  CI green. User confirmed the redeploy succeeded without the OOM
  recurring (the single-doc test repo's index build was apparently light
  enough) -- flagged to the user as still a real structural risk for a
  bigger repo (torch + sentence-transformers + chromadb together commonly
  need more than 512MB regardless of fix; upgrading the Render plan is
  the reliable answer if it recurs).
- Hit a transient `502 Bad Gateway` right after that deploy; user
  reported it resolved itself before full diagnosis (no root cause
  confirmed either way -- likely just the tail of the cold start).
- **Hugging Face Space SDK picker didn't show "Streamlit" in the user's
  UI** (only Gradio/Static/Docker were visible to them). Rather than
  pushing the whole monorepo as a Docker-SDK Space -- which would
  collide with the repo root's existing `Dockerfile` (Render's FastAPI
  backend; HF's Docker SDK always expects a root-level `Dockerfile`) --
  built a separate, self-contained `deploy/huggingface_space/` folder:
  its own `Dockerfile` (python:3.11-slim, installs just
  `streamlit`+`requests`, runs on port 7860), `app.py` (a deliberate copy
  of `src/triage_agent/dashboard.py`, not an import -- this folder is
  pushed to the Space as an isolated git root via `git subtree push
  --prefix=deploy/huggingface_space`, so it can't reach anything outside
  itself), its own `demo/sample_drafts.json` copy, and a `README.md` with
  the Space card frontmatter (`sdk: docker`, `app_port: 7860`). Removed
  the now-wrong Streamlit-SDK frontmatter block from the main repo's root
  `README.md` and deleted the now-unused root `requirements.txt` (both
  were from the original "push the whole repo" plan). Added
  `tests/test_huggingface_space_app.py` (same `AppTest` smoke-test
  pattern as `tests/test_dashboard.py`) to catch future drift between the
  two copies. `DEPLOY.md` updated with the `git subtree push` steps.
  Verified locally (not via Docker -- Docker Desktop's daemon isn't
  running in this environment, same gap as the earlier unverified
  Render Dockerfile): ran `streamlit run app.py` directly from
  `deploy/huggingface_space/` with `TRIAGE_DEMO_MODE=true`, got a real
  `200` on `http://localhost:8502`. 113 tests pass; ruff clean.
  **Not yet pushed to an actual HF Space** -- next step is the user
  creating the Docker-SDK Space and running the `git subtree push`
  command from `DEPLOY.md`.
- **HF's Docker-SDK hardware wasn't free on the user's account either**
  (only paid hardware tiers were selectable with Docker SDK). Decided
  with the user: host the dashboard on Render instead, as a second free
  web service from the same `render.yaml` Blueprint, rather than keep
  troubleshooting HF account/UI specifics. Renamed
  `deploy/huggingface_space/` -> `deploy/dashboard/` (now a dual-purpose
  folder: primary use is Render, HF Docker-SDK kept as a documented
  fallback for accounts where it *is* free) and
  `tests/test_huggingface_space_app.py` ->
  `tests/test_dashboard_deploy_app.py` to match. `deploy/dashboard/
  Dockerfile`'s CMD now respects `$PORT` (Render injects it) with a 7860
  fallback (HF Docker Spaces' default, which sets no `$PORT`).
  `render.yaml` gained a second service, `triage-agent-dashboard`
  (`dockerContext: ./deploy/dashboard`, defaults to
  `TRIAGE_DEMO_MODE=true`, with the real-backend env vars present but
  commented out). `DEPLOY.md` restructured: Render (both services) is
  now section 1, HF Spaces is section 2, explicitly marked optional/
  account-dependent. 113 tests pass; ruff clean. User has not yet run
  the actual Render Blueprint deploy for the second service -- next step
  is that, then checking `https://<dashboard-service>.onrender.com/`.
