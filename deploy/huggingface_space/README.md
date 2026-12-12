---
title: GitHub Issue Triage Agent
emoji: 🏷️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# GitHub Issue Triage Agent -- Review Dashboard

Streamlit UI for reviewing AI-drafted replies to GitHub issues before
anything is posted. This Space runs in demo mode by default
(`TRIAGE_DEMO_MODE=true`): it shows two canned sample drafts, needs no
API keys, and nothing it does calls an LLM or posts anywhere.

To point it at a real backend instead, set `TRIAGE_API_URL` (and
`TRIAGE_REVIEWER_KEY`, matching the backend's `REVIEWER_API_KEY`) as Space
secrets and remove `TRIAGE_DEMO_MODE`.

Full project: https://github.com/AngelD69/github_issue_triage_agent
