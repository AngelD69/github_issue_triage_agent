.PHONY: install test lint run

install:
	uv venv
	uv pip install -e ".[dev]"
	uv run pre-commit install

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

run:
	uv run uvicorn triage_agent.api:app --reload
