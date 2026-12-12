# Deploying this project (free tiers)

Two separate deployments, matching the two separate services in this repo:

| Piece | Where | Needs |
| --- | --- | --- |
| FastAPI webhook backend (`src/triage_agent/api.py`) | Render free tier (Docker) | All real keys: Groq, GitHub, webhook secret |
| Streamlit review dashboard (`src/triage_agent/dashboard.py`) | Hugging Face Spaces | Nothing, if `TRIAGE_DEMO_MODE=true`; otherwise `TRIAGE_API_URL` pointing at the Render deploy |

The dashboard never needs an LLM/GitHub key itself -- it only ever talks to
the FastAPI backend over HTTP (or, in demo mode, reads
`demo/sample_drafts.json`). This keeps the public-facing Space cheap to run
and safe to share: nobody can make it call Groq or GitHub through the UI.

## 1. Render (FastAPI backend)

1. Push this repo to GitHub (if not already).
2. On [render.com](https://render.com): **New -> Blueprint**, point it at
   this repo. It reads `render.yaml` and creates a free-tier Docker web
   service (`triage-agent-api`) from the root `Dockerfile`.
3. In the Render dashboard, fill in every env var marked `sync: false` in
   `render.yaml` (Render will prompt for these -- it won't let you commit
   real secrets into the blueprint file):
   - `GROQ_API_KEY`
   - `GITHUB_TOKEN`
   - `GITHUB_REPO` (`owner/repo` to triage)
   - `GITHUB_WEBHOOK_SECRET` (pick any random string; use the same value
     when you configure the GitHub webhook in step 5)
   - `REVIEWER_API_KEY` -- **set this for any public deployment.** `GET
     /drafts` and `POST /drafts/{id}/decision` have no other access
     control, and thread ids are predictable (`repo--issue-N`); without
     this key, anyone who can reach the URL can list pending drafts or
     submit a fake approve/edit/reject for any issue number they guess.
     Pick any random string and set the dashboard's `TRIAGE_REVIEWER_KEY`
     (step 2) to the same value.
   - `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` (optional -- leave blank
     for no tracing)
4. Deploy. Check `https://<your-service>.onrender.com/health` -- it reports
   `status: ok` plus whether each key is actually set, without ever
   exposing the key values themselves. If `groq_api_key_set` is `false`,
   you missed step 3; the webhook will return a clear `503` with the same
   message instead of a cryptic provider error.
5. On the target GitHub repo: **Settings -> Webhooks -> Add webhook**.
   - Payload URL: `https://<your-service>.onrender.com/webhook/github`
   - Content type: `application/json`
   - Secret: the same string as `GITHUB_WEBHOOK_SECRET`
   - Events: just "Issues"

**Cold starts and free-tier limits:**
- Render's free tier spins the container down when idle and has **no
  persistent disk** -- the Chroma index, SQLite checkpoints, and cost log
  are all wiped on every restart.
- `scripts/start_api.sh` (the Docker entrypoint) rebuilds the Chroma index
  from `GITHUB_REPO` automatically if it's missing on startup, so the
  service is still usable after a cold start -- but the *first* webhook
  after any restart will be slow (GitHub fetch + a one-time embedding-model
  download + re-embedding everything), and approved-but-not-yet-posted
  drafts paused in `human_review` are lost across a restart along with the
  checkpoint DB. This is an inherent limit of the free tier for this
  architecture, not a bug; a paid plan with a persistent disk removes both
  issues.

## 2. Hugging Face Spaces (Streamlit dashboard)

`deploy/huggingface_space/` is a small, self-contained folder (its own
`Dockerfile`, `app.py`, `requirements.txt`, `README.md` with the Space
card frontmatter) -- deliberately separate from the repo root, since the
root already has its own `Dockerfile` for Render's FastAPI backend, and
Hugging Face's Docker SDK always looks for a `Dockerfile` at the Space's
own repo root. Pushing the whole monorepo would make the two collide.
`app.py` is a copy of `src/triage_agent/dashboard.py`, not an import of
it -- this folder can't reach anything outside itself once pushed. If you
change one, change the other.

1. Create a Space at huggingface.co: SDK **Docker**, hardware free CPU
   basic.
2. Add it as a git remote, then push *just this subfolder* as the
   Space's repo root with `git subtree push`:
   ```bash
   git remote add space https://huggingface.co/spaces/<you>/<space-name>
   git subtree push --prefix=deploy/huggingface_space space main
   ```
3. In the Space's **Settings -> Variables and secrets**, set one of:
   - `TRIAGE_DEMO_MODE=true` -- no other variable needed. The dashboard
     shows two canned sample drafts from `demo/sample_drafts.json`;
     approve/edit/reject are fully interactive but don't call any API,
     LLM, or GitHub -- safe for a public demo with zero keys.
   - or `TRIAGE_API_URL=https://<your-render-service>.onrender.com` to
     point it at a real, running backend (reviewers then see and act on
     real pending drafts). Also set `TRIAGE_REVIEWER_KEY` to the same
     value as the backend's `REVIEWER_API_KEY`, or every `/drafts` call
     will get a `401`.
4. The Space's own `requirements.txt` only has `streamlit` and
   `requests` -- it never installs `chromadb`/`sentence-transformers`/
   `langgraph`, so cold start is fast (a few seconds), and its own
   `Dockerfile` has nothing to do with Render's.

## Every environment variable, in one place

| Variable | Used by | Required | Notes |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | API | Yes (non-demo) | Missing -> every run fails fast with a clear `MissingAPIKeyError` / `503`, not a generic 401 |
| `GROQ_BASE_URL` | API | No | Defaults to Groq's OpenAI-compatible endpoint |
| `GROQ_MODEL` | API | No | Defaults to `openai/gpt-oss-120b` |
| `GITHUB_TOKEN` | API | Recommended | Works unauthenticated at much lower rate limits |
| `GITHUB_REPO` | API | Yes | `owner/repo` to triage |
| `GITHUB_WEBHOOK_SECRET` | API | Yes (webhook) | Must match the secret configured on the GitHub webhook |
| `REVIEWER_API_KEY` | API | **Yes for any public deploy** | Guards `/drafts*`; empty means those endpoints are open to anyone who can reach the URL |
| `CHROMA_PERSIST_DIR` | API | No | Defaults to `./data/chroma` |
| `EMBEDDING_MODEL` | API | No | Defaults to `BAAI/bge-small-en-v1.5` |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | API | No | Tracing is a true no-op without these |
| `DRAFT_ONLY` | API | No | **Keep `true`** unless you intend to actually post to GitHub |
| `CONFIDENCE_THRESHOLD` | API | No | Defaults to `0.7` |
| `MAX_SEARCH_RETRIES` / `MAX_STEPS_PER_ISSUE` | API | No | Per-issue step/retry caps |
| `CHECKPOINT_DB_PATH` / `PENDING_DRAFTS_PATH` / `COST_LOG_PATH` | API | No | Local file paths; wiped on Render free-tier restart |
| `MAX_ISSUE_CHARS` | API | No | Truncates oversized issue text before it reaches any prompt |
| `DAILY_COST_CAP_USD` | API | No | Refuses new runs once the day's estimated spend passes this |
| `BLOCK_LIST_TERMS` | API | No | Comma-separated terms that block a run before any LLM call |
| `TRIAGE_API_URL` | Dashboard | No | Defaults to `http://localhost:8000`; point at the Render URL in production |
| `TRIAGE_DEMO_MODE` | Dashboard | No | `true` serves `demo/sample_drafts.json` instead of calling the API |
| `TRIAGE_REVIEWER_KEY` | Dashboard | Yes, if the API sets `REVIEWER_API_KEY` | Sent as `X-Reviewer-Key` on every `/drafts*` call |

## Running both locally

```bash
make install
cp .env.example .env   # fill in real keys
make run                                      # terminal 1: FastAPI on :8000
TRIAGE_API_URL=http://localhost:8000 \
  uv run streamlit run src/triage_agent/dashboard.py   # terminal 2
```

Or try the dashboard with no keys at all:

```bash
TRIAGE_DEMO_MODE=true uv run streamlit run src/triage_agent/dashboard.py
```
