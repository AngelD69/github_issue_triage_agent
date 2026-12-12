# Evaluation results

Eval repo: `pallets/click` (this project's own repo, `AngelD69/github_issue_triage_agent`,
had zero issues when the eval set was built -- see `CLAUDE.md`'s Phase 4 log).
Ground-truth derivation and its known limits are in `eval/README.md`; read
that before trusting `classification_accuracy` as a precise number.

**Discipline followed:** every tuning decision below was made against
`eval/dev.jsonl` only. `eval/heldout.jsonl` was read exactly once, after
tuning was finished, to produce the final table.

## Dev set (n=8) -- baseline vs. agent, before any fix

| Metric | baseline | agent (v1, before fix) |
| --- | --- | --- |
| classification_accuracy | 0.125 | 0.125 |
| retrieval_hit_rate | N/A | 0.125 |
| groundedness_rate | 0.000 | 0.250 |
| avg_latency_seconds | 8.557 | 46.035 |
| avg_cost_usd | 0.001 | 0.003 |

The agent's retrieval step closes the groundedness gap the baseline has by
construction (it has no retrieval context at all) -- that's the one metric
the RAG step is actually supposed to move, and it does, 0.0 -> 0.25.

## Failure analysis on dev

Three failure patterns were identified from the dev-set run above:

1. **Wrong category (7/8 cases).** `true_category` is `other` for all 8 dev
   cases -- the labeling heuristic's fallback, since `pallets/click` leaves
   most closed issues unlabeled. This may be measuring eval-data quality
   more than agent quality. **Not applied this round** (would need a
   richer label scheme or a different eval repo).
2. **Weak retrieval, high cost for no payoff.** 7/8 cases exhausted both
   search retries and the grader still judged retrieval insufficient, at
   38-62s/case. Root cause: `grade_results`'s prompt (which produces
   `suggested_query`) never saw the original issue text -- only the
   current query string and the already-weak chunks -- so it could only
   reword its own query, never pull new technical terms (function names,
   error messages, flags) from the issue itself.
3. **Ungrounded replies still reaching `ready_for_review` (6/8 cases).**
   `write_reply` only hard-blocks on *empty* retrieved chunks, not on
   `grade.is_sufficient is False`; it was trusting the LLM's self-reported
   confidence instead of the already-weak grading signal. **Not applied
   this round.**

## Fix applied: grounding the rewrite-query prompt (#2)

`grade_results.py` now includes the issue title/body (delimited via
`guardrails.wrap_untrusted`, same anti-injection pattern used elsewhere)
and explicitly instructs the model to extract literal function/class
names, error messages, and flag names from the issue when proposing a
better search query.

**Result on dev (n=8), before vs. after:**

| Metric | before fix | after fix |
| --- | --- | --- |
| classification_accuracy | 0.125 | 0.125 |
| retrieval_hit_rate | 0.125 | 0.125 |
| groundedness_rate | 0.250 | 0.250 |
| avg_latency_seconds | 46.035 | 66.223 |
| avg_cost_usd | 0.00267 | 0.00315 |

**Honest read: no measurable improvement on this dev set.** Every quality
metric is identical; latency and cost went up. Two likely reasons, not
mutually exclusive: `n=8` is too small to detect a real effect either way,
and/or the dominant bottleneck here is retrieval *content* (click's docs
may genuinely not cover what these specific issues ask) rather than query
*wording* -- which fix #2 targets. Given the small sample and the known
label-quality caveat above, more dev-set iteration on this repo was judged
likely to overfit to noise rather than produce a real improvement, so
tuning stopped here rather than chasing fix #1 or #3 further this round.

## Final numbers (heldout, n=4, read once)

| Metric | baseline | agent |
| --- | --- | --- |
| classification_accuracy | 0.250 | NOT COMPLETED |
| retrieval_hit_rate | N/A | NOT COMPLETED |
| groundedness_rate | 0.000 | NOT COMPLETED |
| avg_latency_seconds | 8.519 | NOT COMPLETED |
| avg_cost_usd | 0.001 | NOT COMPLETED |

**The agent heldout run did not complete, honestly reported rather than
faked.** `eval/heldout.jsonl` was opened once, as the discipline requires,
and the baseline half ran cleanly (see the table above). The agent half
needs ~5-6 sequential real Groq calls per case; three attempts in a row
hit Groq's **daily** token cap (not per-minute -- a different limit than
the 429 backoff `llm.py` already retries), each time partway through a
different case, right at the edge of the account's 200,000 token/day
free-tier limit (198,566 -> 198,878 -> 199,285 used across this session's
dev-set reruns plus these three attempts). Retrying further would only
burn more of an already near-exhausted daily budget for no result, so
this was stopped rather than repeated.

**What this does and doesn't mean:** it is an external provider-quota
constraint hit during this working session, not a result about the
agent's quality -- the dev-set numbers above (same code path, same
config) are the best available evidence of how the fixed pipeline
performs. The honest move is to say so plainly: rerun
`uv run python eval/run_eval.py --mode agent --split heldout --chroma-dir
eval/eval_chroma --out-name agent_heldout.json --compare-to
baseline_heldout.json` once the daily quota resets (or on a paid Groq
tier), and this table updates from that one additional read -- it does
not need to be read a second "real" time, since no agent output from it
has been seen yet.

## What would most improve these numbers next

In priority order, if continuing past this round:
1. Re-run the eval set against a repo with real category labels (fix #1),
   so `classification_accuracy` measures the classifier instead of label
   sparsity.
2. Structurally force `needs_human_review` (not just a confidence
   threshold) whenever `grade.is_sufficient` is `False` (fix #3) -- cheap,
   and directly targets failure pattern 3 above.
3. A larger eval set (n well above 8/4) before drawing any conclusion from
   a single-digit-point metric change, including this round's fix.
