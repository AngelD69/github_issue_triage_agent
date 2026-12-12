# How to use the GitHub Issue Triage Agent

This is a step-by-step walkthrough of running the project as it stands
(Phase 7, in progress). It does **not** cover the Streamlit dashboard
(`dashboard.py`) — that's still a stub; drafts are reviewed via the CLI or
the API for now. See `SPEC.md` for the design and `CLAUDE.md`'s progress
log for what's done.

## 1. Install

```bash
make install          # uv venv + uv pip install -e ".[dev]" + pre-commit install
cp .env.example .env
```

Fill in `.env`:

- `GROQ_API_KEY` — required for any real LLM call (get one at console.groq.com).
- `GITHUB_TOKEN` — a GitHub personal access token (repo read scope is enough
  for draft-only use; write scope only matters if you ever flip `DRAFT_ONLY`).
- `GITHUB_REPO` — the `owner/repo` this agent triages.
- `GITHUB_WEBHOOK_SECRET` — only needed if you run the FastAPI webhook (step 5).
- Leave `DRAFT_ONLY=true`. The agent will refuse to post to GitHub otherwise
  requiring an explicit approval, and this is the safety rule from `CLAUDE.md`.

## 2. Pull the repo's docs and issues, and build the search index

```bash
uv run python scripts/fetch_data.py            # -> data/issues.json, data/docs.json
uv run python scripts/build_index.py           # -> Chroma index at CHROMA_PERSIST_DIR
```

Sanity-check retrieval before running the full agent:

```bash
uv run python scripts/search_demo.py "how do I configure X?" --collection docs
```

## 3. Run the agent on one real issue (CLI, DRAFT_ONLY)

```bash
uv run python -m triage_agent.run --issue-url https://github.com/<owner>/<repo>/issues/<number>
```

This fetches the issue, runs the full graph (classify → search docs → grade
→ rewrite/retry up to twice → write reply → confidence check), and prints:

- a trace of every node it ran,
- the classification and confidence,
- the draft reply with its cited source URLs,
- the decision (`ready_for_review`, `needs_human_review`, or `cannot_answer`).

It then **pauses** before posting anything and prints the exact resume
command, e.g.:

```bash
uv run python -m triage_agent.run --issue-url <same url> \
  --decision approve --reviewer <your-name>
```

- `--decision approve|edit|reject` — your review decision.
- `--reviewer <name>` — required with `--decision`.
- `--edited-markdown "..."` — only used with `--decision edit`, replaces the
  draft text before it would be posted.

Even with `--decision approve`, nothing is actually posted to GitHub while
`DRAFT_ONLY=true` in `.env` — you'll see `"not posted (DRAFT_ONLY)"` logged.
To let an approved draft actually post a comment/labels, set
`DRAFT_ONLY=false` in `.env` and rerun the resume command. Do this only on a
repo you intend to post to.

## 4. Run the webhook API instead (for real GitHub events)

```bash
make run     # uvicorn triage_agent.api:app --reload
```

Endpoints:

- `POST /webhook/github` — point a GitHub webhook (content type
  `application/json`, secret = `GITHUB_WEBHOOK_SECRET`) at this. Verifies
  the `X-Hub-Signature-256` header, starts a run per new issue, and pauses
  it at human review.
- `GET /drafts` — lists every run currently paused for review (thread id,
  issue, classification, draft, sources).
- `POST /drafts/{thread_id}/decision` — body `{"action": "approve"|"edit"|"reject", "reviewer": "...", "edited_markdown": "..."}`
  (last field only for `edit`). Resumes that run; same `DRAFT_ONLY` rule as
  the CLI applies before anything posts.

Runs are checkpointed to SQLite (`CHECKPOINT_DB_PATH`), so a draft started
by one webhook request can be approved/rejected later via a separate
`POST /drafts/.../decision` call — no need to keep the process alive.

## 5. Evaluate it (don't skip this — see `CLAUDE.md` rule: measure with a real eval set)

Build or rebuild an eval set from any repo (defaults to `EVAL_REPO`/`GITHUB_REPO`):

```bash
uv run python scripts/build_eval_set.py --max-issues 30
# -> eval/dev.jsonl, eval/heldout.jsonl
```

Run the baseline (single LLM call, no retrieval) and the real agent, and
compare them:

```bash
uv run python eval/run_eval.py --mode baseline --split dev
uv run python eval/run_eval.py --mode agent --split dev \
  --chroma-dir eval/eval_chroma --out-name v1_graph.json
```

- `--mode baseline|agent`
- `--split dev|heldout` — **only open `heldout.jsonl` once, at the very end**,
  to report a final, unbiased number. Tune against `dev` only.
- `--chroma-dir <path>` — point at a separate index if you built one for a
  different eval corpus than your live `data/chroma`.
- `--out-name <file>.json` — save under `eval/results/` without overwriting
  a previous run.
- `--compare-to <file>.json` — print a before/after table against an earlier
  results file.

Results and a markdown table are saved under `eval/results/`.

## 6. Tests and lint (run after every change)

```bash
make test
make lint
```

## Notes / limits as of this writing

- The Streamlit dashboard (`dashboard.py`) is a placeholder — review drafts
  via the CLI resume command or the `/drafts` API for now.
- No duplicate-issue detection node yet (deferred by design, see `CLAUDE.md`).
- Langfuse tracing (`observability.py`) is a true no-op until
  `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` are set in `.env` — everything
  above works without it.
- Groq's free tier has both a per-minute and a **per-day** token cap; a
  per-day cap hit means waiting for the daily window to reset, not retrying.
