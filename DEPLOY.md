# Deploying this project (free tiers)

Both services deploy to Render, as two web services from one Blueprint
(`render.yaml`) -- a Hugging Face Space for the dashboard turned out not
to be free on the account this was built with (Docker-SDK Spaces required
paid hardware there), so Render ended up hosting both. An optional,
alternative Hugging Face Space path is kept at the bottom of this doc in
case it works for your account.

| Piece | Where | Needs |
| --- | --- | --- |
| FastAPI webhook backend (`src/triage_agent/api.py`) | Render free tier (Docker) | All real keys: Groq, GitHub, webhook secret |
| Streamlit review dashboard (`deploy/dashboard/app.py`) | Render free tier (Docker), second service | Nothing, if `TRIAGE_DEMO_MODE=true`; otherwise `TRIAGE_API_URL` pointing at the API service |

The dashboard never needs an LLM/GitHub key itself -- it only ever talks to
the FastAPI backend over HTTP (or, in demo mode, reads
`demo/sample_drafts.json`). This keeps the public-facing dashboard cheap to
run and safe to share: nobody can make it call Groq or GitHub through the UI.

## 1. Render -- both services, one Blueprint

1. Push this repo to GitHub (if not already).
2. On [render.com](https://render.com): **New -> Blueprint**, point it at
   this repo. It reads `render.yaml` and creates **two** free-tier Docker
   web services:
   - `triage-agent-api` -- the FastAPI backend, from the root `Dockerfile`.
   - `triage-agent-dashboard` -- the Streamlit dashboard, from
     `deploy/dashboard/Dockerfile` (a separate, minimal image -- just
     `streamlit` + `requests`, no `chromadb`/`torch`/`langgraph`).
3. In the Render dashboard, fill in every env var marked `sync: false` in
   `render.yaml` for `triage-agent-api` (Render will prompt for these --
   it won't let you commit real secrets into the blueprint file):
   - `GROQ_API_KEY`
   - `GITHUB_TOKEN`
   - `GITHUB_REPO` (`owner/repo` to triage)
   - `GITHUB_WEBHOOK_SECRET` (pick any random string; use the same value
     when you configure the GitHub webhook in step 6)
   - `REVIEWER_API_KEY` -- **set this for any public deployment.** `GET
     /drafts` and `POST /drafts/{id}/decision` have no other access
     control, and thread ids are predictable (`repo--issue-N`); without
     this key, anyone who can reach the URL can list pending drafts or
     submit a fake approve/edit/reject for any issue number they guess.
     Pick any random string.
   - `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` (optional -- leave blank
     for no tracing)
4. `triage-agent-dashboard` defaults to `TRIAGE_DEMO_MODE=true` (no setup
   needed -- shows two canned sample drafts, nothing posts anywhere). To
   show real drafts instead, in `render.yaml` comment out
   `TRIAGE_DEMO_MODE` and uncomment `TRIAGE_API_URL` (set it to
   `triage-agent-api`'s actual `.onrender.com` URL) and
   `TRIAGE_REVIEWER_KEY` (same value as `triage-agent-api`'s
   `REVIEWER_API_KEY`), then redeploy.
5. Deploy. Check `https://<api-service>.onrender.com/health` -- it reports
   `status: ok` plus whether each key is actually set (never the values
   themselves) and `index_build_status` (the Chroma index builds in the
   background after the port is already bound, so `/health` responds
   immediately even mid-build). If `groq_api_key_set` is `false`, you
   missed step 3; the webhook will return a clear `503` with the same
   message instead of a cryptic provider error.
6. On the target GitHub repo: **Settings -> Webhooks -> Add webhook**.
   - Payload URL: `https://<api-service>.onrender.com/webhook/github`
   - Content type: `application/json`
   - Secret: the same string as `GITHUB_WEBHOOK_SECRET`
   - Events: just "Issues"

**Cold starts and free-tier limits:**
- Render's free tier spins containers down when idle and has **no
  persistent disk** -- the Chroma index, SQLite checkpoints, and cost log
  are all wiped on every restart of `triage-agent-api`.
- The index build runs in a background thread after `triage-agent-api`'s
  port is already bound (see `/health`'s `index_build_status`), so a slow
  cold start no longer fails Render's port-detection check the way it did
  before this was fixed. It does mean the *first* real webhook after any
  restart can still be slow (GitHub fetch + a one-time embedding-model
  download + re-embedding everything), and approved-but-not-yet-posted
  drafts paused in `human_review` are lost across a restart along with the
  checkpoint DB.
- **The embedding stack (`torch` + `sentence-transformers` + `chromadb`)
  can still exceed Render's free 512MB RAM on a larger repo**, independent
  of the timing fix above -- this isn't guaranteed safe just because it
  worked on a small test repo. If `triage-agent-api` OOMs or crash-loops,
  the reliable fix is upgrading its Render plan (e.g. Starter, ~$7/mo,
  1GB) rather than tuning further.
- `triage-agent-dashboard` has no such risk -- it only installs
  `streamlit`+`requests`, so it stays well under the free tier's limits.

## 2. Optional: Hugging Face Spaces instead (if Docker-SDK is free on your account)

`deploy/dashboard/` doubles as a Docker-SDK Hugging Face Space, if your
account offers free CPU-basic hardware with that SDK (it didn't on the
account this was built with -- Render ended up hosting the dashboard
instead, per section 1 above). Its `app.py` is a copy of
`src/triage_agent/dashboard.py`, not an import of it -- this folder can't
reach anything outside itself once pushed, and the repo root already has
its own `Dockerfile` (Render's FastAPI backend) that a whole-repo push
would collide with, since HF's Docker SDK always looks for a `Dockerfile`
at the Space's own repo root. If you change one copy, change the other.

1. Create a Space at huggingface.co: SDK **Docker**, hardware free CPU
   basic.
2. Add it as a git remote, then push *just this subfolder* as the
   Space's repo root with `git subtree push`:
   ```bash
   git remote add space https://huggingface.co/spaces/<you>/<space-name>
   git subtree push --prefix=deploy/dashboard space main
   ```
3. In the Space's **Settings -> Variables and secrets**, set
   `TRIAGE_DEMO_MODE=true`, or `TRIAGE_API_URL` + `TRIAGE_REVIEWER_KEY` to
   point at the real Render API, same as step 4 above.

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
