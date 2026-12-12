#!/usr/bin/env sh
# Render/Docker entrypoint for the FastAPI backend.
#
# Starts uvicorn directly and immediately -- Render's health check expects
# a port bound quickly, and a slow index build must never block that (it
# used to run fetch_data.py/build_index.py here, before uvicorn started,
# which made Render's "no open ports detected" check fail on a slow cold
# start). The index build itself now happens inside api.py's startup hook,
# in a background thread, after the port is already open.
set -e
exec uvicorn triage_agent.api:app --host 0.0.0.0 --port "${PORT:-8000}"
