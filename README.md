---
title: GitHub Issue Triage Agent
emoji: 🏷️
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: src/triage_agent/dashboard.py
pinned: false
---

# GitHub Issue Triage Agent

An agent that reads new GitHub issues, classifies them, searches the
target repo's docs (RAG over a local Chroma index), drafts a grounded
reply with cited sources, and pauses for a human to approve, edit, or
reject it before anything is ever posted. It never posts on its own:
`DRAFT_ONLY` defaults to `true`, and the only code path that can call
GitHub's write API checks that flag itself, every time.

Try the dashboard with no keys at all: see [DEPLOY.md](./DEPLOY.md) for
the Hugging Face Space (demo mode) and Render (live backend) deploys, or
run `TRIAGE_DEMO_MODE=true uv run streamlit run src/triage_agent/dashboard.py`
locally.

## How it works

```mermaid
flowchart TD
    A[New GitHub issue] --> B[guard_issue\nblock list, cost cap, size cap]
    B --> C[classify\nbug / question / feature / duplicate / other]
    C --> D[search_docs\nChroma + bge-small embeddings]
    D --> E[grade_results\nis retrieval good enough?]
    E -- insufficient, retries left --> F[rewrite_query]
    F --> D
    E -- sufficient, or retries exhausted --> G[write_reply\ngrounded draft + cited sources]
    G --> H[confidence_check]
    H --> I((human_review\nLangGraph interrupt))
    I -- approve / edit / reject --> J[finalize\npost iff approved AND NOT DRAFT_ONLY\nalways logs the outcome]
    J --> K[(data/agent_runs.jsonl)]
```

A run can pause for days at the `human_review` interrupt and be resumed by
a completely different process -- state is checkpointed to SQLite, which
is what makes the webhook API's two-step `POST /webhook/github` then later
`POST /drafts/{id}/decision` possible.

## Tech stack

| Concern | Choice |
| --- | --- |
| Agent flow | LangGraph (graph + persistent interrupt/resume) |
| Structured data | Pydantic v2, with a bounded retry on any invalid LLM output |
| LLM | Groq, via its OpenAI-compatible API (model/base URL are config-only) |
| RAG | Chroma (local) + `sentence-transformers` (`BAAI/bge-small-en-v1.5`) |
| GitHub access | `requests` against the REST API, ETag-cached on disk |
| Webhook backend | FastAPI |
| Review UI | Streamlit |
| Tracing | Langfuse (a true no-op until its keys are set) |
| Tests | pytest, 111 tests, no real network/LLM calls in the suite |
| Deploy | Render free tier (API, Docker) + Hugging Face Spaces (dashboard) |

## Results

Full write-up, including what failed and what was done about it, is in
[eval/RESULTS.md](./eval/RESULTS.md). Headline numbers (`pallets/click`,
heldout split, read only once at the end):

See `eval/RESULTS.md` for the table -- it's generated from
`eval/results/*.json`, not retyped by hand, so it never drifts from the
numbers a rerun would produce.

## Setup

```bash
make install
cp .env.example .env   # fill in GROQ_API_KEY, GITHUB_TOKEN, GITHUB_REPO, ...
uv run python scripts/fetch_data.py
uv run python scripts/build_index.py
```

Run one issue through the CLI (prints the full trace, pauses for approval,
never posts while `DRAFT_ONLY=true`):

```bash
uv run python -m triage_agent.run --issue-url https://github.com/<owner>/<repo>/issues/<n>
```

Run the webhook API + dashboard together:

```bash
make run                                                     # terminal 1
TRIAGE_API_URL=http://localhost:8000 uv run streamlit run src/triage_agent/dashboard.py   # terminal 2
```

Full step-by-step usage (webhook payloads, eval commands, every CLI flag)
is in [USAGE.md](./USAGE.md). Deployment steps and every environment
variable are in [DEPLOY.md](./DEPLOY.md).

## Limitations

- **No duplicate-detection node.** `classify` guesses `category=duplicate`
  but it is never cross-checked against `search_similar_issues`; a real
  duplicate check was scoped out, not forgotten.
- **Eval ground truth is weak on `pallets/click`.** Most closed issues
  there carry no type label, so `true_category` falls back to `other` for
  the large majority of cases -- treat `classification_accuracy` as a
  directional signal, not a precise number. See `eval/README.md` and
  `eval/RESULTS.md` for the detail.
- **`retrieval_hit_rate` for the agent is self-reported**, not checked
  against a human-labeled relevant-doc judgment (the eval set doesn't carry
  one).
- **Render free tier has no persistent disk.** The Chroma index,
  checkpoint DB, and cost log are rebuilt/reset on every cold start; see
  DEPLOY.md.
- **Groq's free tier has a strict daily token cap** (not just per-minute),
  which can and did stall real eval runs for several minutes until the
  window rolled over.
- Langfuse tracing across a human-review pause/resume produces two
  separate traces, not one continuous one (stitching them was out of
  scope).

## Demo script (~2 minutes)

1. Open the Space (or run the dashboard locally in demo mode). Point out
   the "Pending review" tab already has two sample drafts -- no keys, no
   backend, nothing posts.
2. Open the first draft: show the classification + confidence, the cited
   source links, and the editable draft text.
3. Edit a sentence in the draft, click **Approve edited text** -- show the
   confirmation and that the draft disappears from the pending list.
4. Switch to **Past decisions** -- show the real run history from
   `data/agent_runs.jsonl` (if running against a live backend) and that
   every row records whether anything was actually posted.
5. Switch to **Eval scores** -- show the baseline-vs-agent table and
   mention the one concrete fix from `eval/RESULTS.md` (grounding the
   search-retry prompt in the actual issue text).
6. (If showing the live backend) `curl` a fake GitHub webhook payload at
   `/webhook/github`, then show the new draft appear in the dashboard,
   then approve it and point out the log line proves `DRAFT_ONLY` still
   blocked the actual GitHub post.
