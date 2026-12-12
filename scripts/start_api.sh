#!/usr/bin/env sh
# Render/Docker entrypoint for the FastAPI backend.
#
# Render's free tier has no persistent disk, so the Chroma index and
# checkpoint/cost-log SQLite files are wiped on every restart. This script
# rebuilds the index from GITHUB_REPO on cold start if it's missing, so the
# first real webhook after a restart doesn't fail outright -- it does mean
# the first request after any restart is slow (fetches docs/issues from
# GitHub, downloads the embedding model once, re-embeds everything).
#
# If GROQ_API_KEY/GITHUB_REPO aren't set, the API still starts (so /health
# reports the problem clearly); it just can't run real triage until they are.
set -e

if [ -n "$GITHUB_REPO" ] && [ ! -d "${CHROMA_PERSIST_DIR:-./data/chroma}" ]; then
  echo "[start_api] No Chroma index found at ${CHROMA_PERSIST_DIR:-./data/chroma}; building one for $GITHUB_REPO..."
  python scripts/fetch_data.py || echo "[start_api] fetch_data.py failed (check GITHUB_TOKEN/GITHUB_REPO) -- continuing without a fresh index."
  python scripts/build_index.py || echo "[start_api] build_index.py failed -- continuing without an index; retrieval will return nothing."
else
  echo "[start_api] Skipping index build (GITHUB_REPO unset, or an index already exists)."
fi

exec uvicorn triage_agent.api:app --host 0.0.0.0 --port "${PORT:-8000}"
