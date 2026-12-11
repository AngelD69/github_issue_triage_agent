# Evaluation set

`scripts/build_eval_set.py` turns closed issues from a GitHub repo into eval
cases and writes two files:

- `eval/dev.jsonl` -- tune everything (prompts, retrieval settings,
  thresholds) against this split, as much as you like.
- `eval/heldout.jsonl` -- **read this only once**, after all tuning is
  done, to report final numbers. Don't iterate against it; doing so turns
  it into another dev set and it stops measuring anything useful.

## How ground truth is derived (and its limits)

GitHub issues don't come with a clean "type" taxonomy, and `pallets/click`
(the repo this eval set was built from) is typical: most closed issues
carry no type label at all, plus a few maintenance labels like
`rejected AI` (an auto-filter for spam/test issues -- those are excluded
from the eval set entirely, not scored).

- `true_category` is a best-effort keyword match over GitHub labels
  (`eval/labeling.py: category_from_labels`): a label containing "bug" ->
  `bug`, "enhancement"/"feature" -> `feature`, "question"/"support" ->
  `question`, "duplicate" -> `duplicate`. Everything else, including
  unlabeled issues, falls back to `other`. **This is a real limitation**:
  given this repo's actual label usage, `other` dominates. Treat
  classification accuracy here as a weak, directional signal, not a
  precise number -- a richer label scheme on a different repo would do
  better.
- `is_duplicate` / `duplicate_of` come from a `duplicate` label, OR a
  regex match for "duplicate of #N" / "dup of #N" in the issue body or its
  comments (`eval/labeling.py: detect_duplicate`).
- `accepted_answer` is the body of the last comment whose author has
  `author_association` OWNER/MEMBER/COLLABORATOR, if any. GitHub issues
  have no real "accepted answer" concept (unlike e.g. Discussions or
  Stack Overflow), so this is a proxy for "a maintainer's resolution
  comment," not a verified acceptance.

## Baseline

`eval/run_eval.py --mode baseline` makes exactly one LLM call per issue
(no retrieval, no graph), then a second LLM-as-judge call that checks the
reply's groundedness against an *empty* context -- so a low groundedness
score there is expected by construction. That gap is the point: it's what
the real retrieval-augmented agent (once built) should close. Results are
saved to `eval/results/baseline.json`.

## Metrics

- **classification_accuracy** -- predicted category == `true_category`.
- **duplicate_precision / duplicate_recall** -- predicted `is_duplicate` vs.
  `true_is_duplicate`. `None` when there are no eligible samples (e.g. zero
  predicted positives for precision) rather than a misleading 0.0.
- **retrieval_hit_rate** -- whether a relevant chunk appears in the top-k
  retrieved results. Always `None` for the baseline, which has no
  retrieval step. For `--mode agent`, this is a **self-reported proxy**:
  "the grader LLM judged retrieval sufficient AND at least one chunk came
  back" -- not a verified ground-truth label, since the eval cases don't
  carry human-annotated "which doc is relevant" judgments. Treat it as a
  rough signal the agent itself believes it found something, not proof it
  found the right thing.
- **groundedness_rate** -- fraction of replies the LLM-as-judge marked as
  fully supported by the retrieved context.
- **avg_latency_seconds / avg_cost_usd / total_cost_usd** -- wall-clock
  time and an *approximate* dollar cost per issue (see the pricing table in
  `src/triage_agent/llm.py`; it's a rough estimate, not live pricing).
