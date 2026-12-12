"""Push eval cases to a Langfuse dataset and log per-case scores.

Entirely optional, like the rest of the Langfuse integration: with no
Langfuse keys configured, push_eval_results() is a no-op.
"""

from typing import Any

from langfuse.api.commons.errors.not_found_error import NotFoundError

from eval.schemas import EvalCase
from triage_agent.config import Settings
from triage_agent.observability import get_langfuse_client


def _ensure_dataset(client, dataset_name: str) -> None:
    try:
        client.get_dataset(dataset_name)
    except NotFoundError:
        client.create_dataset(
            name=dataset_name,
            description="GitHub issue triage eval cases, built from closed issues.",
        )


def push_eval_results(
    cases: list[EvalCase],
    per_case: list[dict[str, Any]],
    *,
    split: str,
    mode: str,
    settings: Settings,
) -> None:
    """Push each case as a Langfuse dataset item and log its per-case scores.

    `per_case` entries are matched to `cases` by position (same order
    run_agent/run_baseline iterated them in). A `trace_id` key in a
    per_case entry, if present, links that case's scores to its trace.
    """
    client = get_langfuse_client(settings)
    if client is None:
        return

    dataset_name = f"triage-{split}"
    _ensure_dataset(client, dataset_name)

    for case, result in zip(cases, per_case, strict=True):
        client.create_dataset_item(
            dataset_name=dataset_name,
            input={"title": case.title, "body": case.body},
            expected_output={
                "category": case.true_category.value,
                "is_duplicate": case.is_duplicate,
            },
            metadata={"issue_number": case.issue_number, "repo": case.repo, "mode": mode},
        )

        trace_id = result.get("trace_id")
        score_metadata = {"mode": mode, "issue_number": case.issue_number}

        client.create_score(
            name="classification_correct",
            value=1.0 if result["predicted_category"] == result["true_category"] else 0.0,
            data_type="BOOLEAN",
            trace_id=trace_id,
            metadata=score_metadata,
        )
        if "is_grounded" in result:
            client.create_score(
                name="groundedness",
                value=1.0 if result["is_grounded"] else 0.0,
                data_type="BOOLEAN",
                trace_id=trace_id,
                metadata=score_metadata,
            )
        if "retrieval_hit" in result:
            client.create_score(
                name="retrieval_hit",
                value=1.0 if result["retrieval_hit"] else 0.0,
                data_type="BOOLEAN",
                trace_id=trace_id,
                metadata=score_metadata,
            )
        client.create_score(
            name="cost_usd",
            value=result["cost_usd"],
            data_type="NUMERIC",
            trace_id=trace_id,
            metadata=score_metadata,
        )
        client.create_score(
            name="latency_seconds",
            value=result["latency_seconds"],
            data_type="NUMERIC",
            trace_id=trace_id,
            metadata=score_metadata,
        )

    client.flush()
