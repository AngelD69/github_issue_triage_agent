"""FastAPI webhook backend.

Stub for Phase 1 scaffold: a health check only. The real GitHub webhook
endpoint (verifying signatures, enqueuing issues into the graph) lands in a
later phase.
"""

from fastapi import FastAPI

app = FastAPI(title="triage-agent")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}
