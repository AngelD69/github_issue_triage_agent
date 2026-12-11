"""Builds/rebuilds the Chroma index from data/docs.json and data/issues.json.

Run scripts/fetch_data.py first to populate those files.
Run with: uv run python scripts/build_index.py
"""

from triage_agent.rag import build_index


def main() -> None:
    counts = build_index()
    print(f"Indexed {counts['doc_chunks']} doc chunks and {counts['issue_chunks']} issue chunks.")


if __name__ == "__main__":
    main()
