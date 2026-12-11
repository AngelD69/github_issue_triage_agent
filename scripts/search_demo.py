"""Tries a query against the built index from the terminal.

Run with:
    uv run python scripts/search_demo.py "how do I configure the agent?"
    uv run python scripts/search_demo.py "crash on startup" --collection issues --k 3
"""

import argparse

from triage_agent.rag import search_docs, search_similar_issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--collection", choices=["docs", "issues"], default="docs")
    args = parser.parse_args()

    search = search_docs if args.collection == "docs" else search_similar_issues
    results = search(args.query, k=args.k)

    if not results:
        print("No results. Did you run scripts/build_index.py first?")
        return

    for i, chunk in enumerate(results, start=1):
        snippet = chunk.text.strip().replace("\n", " ")
        if len(snippet) > 300:
            snippet = snippet[:300] + "..."
        print(f"\n[{i}] score={chunk.score:.3f}  {chunk.source_url}")
        print(snippet)


if __name__ == "__main__":
    main()
