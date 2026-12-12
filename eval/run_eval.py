"""Runs the evaluation harness and prints a markdown report.

Modes:
  --mode baseline  one LLM call per issue, no retrieval, no graph
  --mode agent     the full LangGraph pipeline (classify/search/grade/write/
                    confidence), with real retrieval

Run with:
    uv run python eval/run_eval.py --mode baseline --split dev
    uv run python eval/run_eval.py --mode agent --split dev
    uv run python eval/run_eval.py --mode agent --split heldout   # once, at the end
"""

import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.langfuse_push import push_eval_results  # noqa: E402
from eval.metrics import (  # noqa: E402
    classification_accuracy,
    duplicate_precision_recall,
    groundedness_rate,
    mean,
    retrieval_hit_rate,
)
from eval.report import comparison_markdown, metrics_to_markdown  # noqa: E402
from eval.schemas import BaselineOutput, EvalCase, GroundednessJudgement  # noqa: E402
from triage_agent.config import Settings, get_settings  # noqa: E402
from triage_agent.graph import build_graph  # noqa: E402
from triage_agent.llm import CallUsage, call_structured, get_client  # noqa: E402
from triage_agent.llm import call_structured as real_call_structured  # noqa: E402
from triage_agent.observability import traced_run  # noqa: E402
from triage_agent.schemas import Issue  # noqa: E402
from triage_agent.state import TriageState  # noqa: E402


def _load_cases(split_path: Path) -> list[EvalCase]:
    cases = []
    with split_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(EvalCase.model_validate_json(line))
    return cases


def _baseline_prompt(case: EvalCase) -> str:
    return (
        "You are triaging a GitHub issue with no access to project docs or past "
        "issues. Respond with JSON matching this schema:\n"
        '{"category": "bug" | "question" | "feature" | "duplicate" | "other", '
        '"confidence": float 0-1, "short_reason": string, '
        '"is_duplicate": boolean, "duplicate_reason": string, '
        '"answer_markdown": string}\n\n'
        f"Title: {case.title}\nBody: {case.body}\n"
    )


def _groundedness_prompt(answer_markdown: str, retrieved_texts: list[str]) -> str:
    if retrieved_texts:
        context = "\n\n".join(f"[chunk {i + 1}] {t}" for i, t in enumerate(retrieved_texts))
    else:
        context = "(no reference chunks were retrieved)"
    return (
        "You are a strict fact-checker. Given the reference chunks below, decide "
        "whether every factual claim in the reply is supported by them. If no "
        "chunks are given, any specific factual claim about the project is "
        "unsupported. Respond with JSON matching this schema:\n"
        '{"is_grounded": boolean, "unsupported_claims": [string, ...]}\n\n'
        f"Reference chunks:\n{context}\n\nReply to check:\n{answer_markdown}\n"
    )


def _tracked_call_structured(tracker: dict, model_hint: str):
    """A call_structured stand-in that accumulates cost into `tracker["cost"]`.

    Nodes call call_structured without return_usage; this wraps the real
    function, forces return_usage=True under the hood, adds the cost, and
    hands back only the parsed result so the node code is unaffected.
    """

    def _call(*args, **kwargs):
        kwargs["return_usage"] = True
        result, usage = real_call_structured(*args, **kwargs)
        usage: CallUsage
        tracker["cost"] += usage.estimate_cost_usd(kwargs.get("model", model_hint))
        return result

    return _call


def run_agent(cases: list[EvalCase], settings: Settings) -> dict:
    """The full LangGraph pipeline: classify -> search -> grade -> write -> confidence."""
    graph = build_graph(settings=settings)
    judge_client = get_client(settings)
    per_case = []

    for case in cases:
        issue = Issue(
            number=case.issue_number,
            title=case.title,
            body=case.body,
            author="unknown",
            repo=case.repo,
            labels=case.labels,
            state="closed",
            url=case.source_url,
        )

        tracker = {"cost": 0.0}
        start = time.perf_counter()
        with (
            traced_run(settings, repo=case.repo, issue_number=case.issue_number) as trace,
            patch(
                "triage_agent.nodes.classify.call_structured",
                side_effect=_tracked_call_structured(tracker, settings.groq_model),
            ),
            patch(
                "triage_agent.nodes.grade_results.call_structured",
                side_effect=_tracked_call_structured(tracker, settings.groq_model),
            ),
            patch(
                "triage_agent.nodes.write_reply.call_structured",
                side_effect=_tracked_call_structured(tracker, settings.groq_model),
            ),
        ):
            final_state = graph.invoke(
                TriageState(issue=issue),
                config={"configurable": {"thread_id": f"eval-{case.repo}#{case.issue_number}"}},
            )
            if final_state.get("classification"):
                trace.add_tag(f"category-{final_state['classification'].category.value}")
            trace_id = trace.get_trace_id()
        latency = time.perf_counter() - start

        draft = final_state["draft"]
        grade = final_state["grade"]
        retrieved_chunks = final_state["retrieved_chunks"]

        judgement, judge_usage = call_structured(
            client=judge_client,
            model=settings.groq_model,
            prompt=_groundedness_prompt(draft.answer_markdown, [c.text for c in retrieved_chunks]),
            response_model=GroundednessJudgement,
            return_usage=True,
        )
        tracker["cost"] += judge_usage.estimate_cost_usd(settings.groq_model)

        predicted_category = final_state["classification"].category.value
        per_case.append(
            {
                "issue_number": case.issue_number,
                "true_category": case.true_category.value,
                "predicted_category": predicted_category,
                "true_is_duplicate": case.is_duplicate,
                "predicted_is_duplicate": predicted_category == "duplicate",
                "retrieval_hit": bool(grade and grade.is_sufficient and retrieved_chunks),
                "is_grounded": judgement.is_grounded,
                "retry_count": final_state["retry_count"],
                "decision": final_state["decision"].value if final_state["decision"] else None,
                "latency_seconds": latency,
                "cost_usd": tracker["cost"],
                "trace_id": trace_id,
            }
        )

    dup_metrics = duplicate_precision_recall(
        [c["predicted_is_duplicate"] for c in per_case],
        [c["true_is_duplicate"] for c in per_case],
    )

    aggregate = {
        "n_cases": len(per_case),
        "classification_accuracy": classification_accuracy(
            [c["predicted_category"] for c in per_case],
            [c["true_category"] for c in per_case],
        ),
        "duplicate_precision": dup_metrics.precision,
        "duplicate_recall": dup_metrics.recall,
        "retrieval_hit_rate": retrieval_hit_rate([c["retrieval_hit"] for c in per_case]),
        "groundedness_rate": groundedness_rate([c["is_grounded"] for c in per_case]),
        "avg_latency_seconds": mean([c["latency_seconds"] for c in per_case]),
        "avg_cost_usd": mean([c["cost_usd"] for c in per_case]),
        "total_cost_usd": sum(c["cost_usd"] for c in per_case),
    }

    return {"mode": "agent", "per_case": per_case, "aggregate": aggregate}


def run_baseline(cases: list[EvalCase], settings: Settings) -> dict:
    """One LLM call per issue (no retrieval, no graph), then a judge call."""
    client = get_client(settings)
    per_case = []

    for case in cases:
        start = time.perf_counter()
        with traced_run(settings, repo=case.repo, issue_number=case.issue_number) as trace:
            prediction, usage = call_structured(
                client=client,
                model=settings.groq_model,
                prompt=_baseline_prompt(case),
                response_model=BaselineOutput,
                return_usage=True,
                settings=settings,
            )
            judgement, judge_usage = call_structured(
                client=client,
                model=settings.groq_model,
                prompt=_groundedness_prompt(prediction.answer_markdown, []),
                response_model=GroundednessJudgement,
                return_usage=True,
                settings=settings,
            )
            trace.add_tag(f"category-{prediction.category.value}")
            trace_id = trace.get_trace_id()
        latency = time.perf_counter() - start
        cost = usage.estimate_cost_usd(settings.groq_model) + judge_usage.estimate_cost_usd(
            settings.groq_model
        )

        per_case.append(
            {
                "issue_number": case.issue_number,
                "true_category": case.true_category.value,
                "predicted_category": prediction.category.value,
                "true_is_duplicate": case.is_duplicate,
                "predicted_is_duplicate": prediction.is_duplicate,
                "is_grounded": judgement.is_grounded,
                "latency_seconds": latency,
                "cost_usd": cost,
                "trace_id": trace_id,
            }
        )

    dup_metrics = duplicate_precision_recall(
        [c["predicted_is_duplicate"] for c in per_case],
        [c["true_is_duplicate"] for c in per_case],
    )

    aggregate = {
        "n_cases": len(per_case),
        "classification_accuracy": classification_accuracy(
            [c["predicted_category"] for c in per_case],
            [c["true_category"] for c in per_case],
        ),
        "duplicate_precision": dup_metrics.precision,
        "duplicate_recall": dup_metrics.recall,
        "retrieval_hit_rate": retrieval_hit_rate([]),  # baseline has no retrieval step
        "groundedness_rate": groundedness_rate([c["is_grounded"] for c in per_case]),
        "avg_latency_seconds": mean([c["latency_seconds"] for c in per_case]),
        "avg_cost_usd": mean([c["cost_usd"] for c in per_case]),
        "total_cost_usd": sum(c["cost_usd"] for c in per_case),
    }

    return {"mode": "baseline", "per_case": per_case, "aggregate": aggregate}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["baseline", "agent"], default="baseline")
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--eval-dir", type=Path, default=Path("eval"))
    parser.add_argument(
        "--chroma-dir",
        default=None,
        help="Chroma dir to search in agent mode; defaults to CHROMA_PERSIST_DIR from .env",
    )
    parser.add_argument(
        "--out-name",
        default=None,
        help="Results filename under eval/results/. Defaults to v1_graph.json (agent) "
        "or baseline.json (baseline). Use e.g. v2_rewrite_query.json for a tuning iteration.",
    )
    parser.add_argument(
        "--compare-to",
        default="baseline.json",
        help="Results filename under eval/results/ to print a comparison table against. "
        "Defaults to baseline.json; pass e.g. v1_graph.json to compare against the prior "
        "iteration instead.",
    )
    args = parser.parse_args()

    if args.split == "heldout":
        print(
            "Reporting on heldout.jsonl -- remember: read this once, after "
            "all tuning is done on dev.jsonl.\n"
        )

    split_path = args.eval_dir / f"{args.split}.jsonl"
    cases = _load_cases(split_path)
    if not cases:
        raise SystemExit(f"{split_path} is empty. Run scripts/build_eval_set.py first.")

    settings = get_settings()
    if args.mode == "agent" and args.chroma_dir:
        settings = settings.model_copy(update={"chroma_persist_dir": args.chroma_dir})

    results = (
        run_baseline(cases, settings) if args.mode == "baseline" else run_agent(cases, settings)
    )

    push_eval_results(
        cases, results["per_case"], split=args.split, mode=args.mode, settings=settings
    )

    results_dir = args.eval_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    default_out_name = "v1_graph.json" if args.mode == "agent" else "baseline.json"
    out_name = args.out_name or default_out_name
    out_path = results_dir / out_name
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(metrics_to_markdown(f"{args.mode} ({args.split}, n={len(cases)})", results["aggregate"]))
    print(f"\nSaved per-case results to {out_path}")

    compare_path = results_dir / args.compare_to
    if args.mode == "agent" and compare_path.exists() and compare_path != out_path:
        compare_results = json.loads(compare_path.read_text(encoding="utf-8"))
        print()
        print(
            comparison_markdown(
                compare_results["aggregate"],
                results["aggregate"],
                left_label=compare_path.stem,
                right_label=out_path.stem,
            )
        )


if __name__ == "__main__":
    main()
