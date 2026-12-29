# Independent confirmation review

This package checks proposed Phase C and D records against [the plan](../../../PLAN.md). It runs offline. It has no scheduler, split loader, checkpoint search or promotion function. All examples in the tests use generated numbers and identifiers.

The original paired review already checks matched exposure, common suffixes, primary thresholds and paired intervals. Its single lock could be assembled after seeing cases. It could also receive a p-value list without a registered test, miss a skipped training boundary, or accept two arms whose serving workload changed together. This extension checks each of those conditions separately. Existing evaluator releases remain reproducible.

## Commitments and custody

Use canonical sorted compact JSON and SHA-256 via `evaluation.long_context.digest`. Keep the private packet, raw records, document identifiers and individual results outside version control. A digest detects a change relative to an independent record. It cannot establish who signed off, when they did so, the validity of a source audit, or whether the training worker used the claimed weights. Keep the reviewed release, order, lineage and checkpoint receipts with the independent auditor.

1. **Before finalist continuation**, freeze the development shortlist in `selection.score`. Include the full roster of up to 38 distinct seed-42 screens, failures and holds, up to four finalists, input order, development panel and serving workload. A complete screen has 512 updates and 268,435,456 positions. Each completed finalist supplies its continuation from that checkpoint through update 2,048 and its separately pinned matched-cost checkpoint. Include any teacher hours. Rank the iterative and single-pass groups separately by lower four-domain causal NLL at matched hours, higher net exact, then lower serving seconds per token. Ties and unmatched budgets leave the choice open. Freeze the shortlist digest and the digest of the selection report.
2. **Before case access**, use `contract.intent_id` on the public fields and independently record the digest. Run `contract.verify_intent` on these fields and the recorded digest. Pin the analysis sources, ordered training schedule, tokenizer, Nex inventory, exclusion audit, selected variants, scale, recipe/source IDs, paired order, run identifiers, seed list, decoder, rounds, parameter counts and route definition. Register the trainer-H100-hour target, tolerance, within-stage exposure bands, secondary family, test directions and serving workload commitments. Use `review.grid_id` to bind spans, batches, workload IDs, warmups and repeats. The transfer registration also needs a separate reviewed confirmation decision and the approved larger pair.
3. **Only after independent authorization**, the custodian adds four fields to the intent. Use `intent` for the original commitment, `language` from `evaluation.decision.language_inventory`, `memory` for the approved bilingual design, and `prompts` from `contract.prompt_id`. Independently record the resulting complete lock digest before evaluating models. The design uses the constructed cohort only. Keep naturally occurring documents and their available lengths in a separate report.
4. **After measurements**, authenticate the raw records independently. Use `review.evidence_id` over the complete lock ID, comparison records, histories and serving timings. Register this third digest outside the input file. No record supplied by this reader authorizes access to any cases or a transfer run.

The exact synthetic packet builders are [fixture](tests/test_review.py), [chain](tests/test_stages.py) and [bundle](tests/test_selection.py). The CLI accepts a single approved JSON object on stdin with `lock`, `inventory`, `comparisons`, `histories`, optional `timings` and the appropriate `nominees` or `previous` record. It rejects duplicate keys, embedded authorization fields and existing output files.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -m confirmation --registered "$INTENT" --expected "$PANEL_LOCK" \
  --evidence "$AUDITOR_RECORD" --out "$NEW_PRIVATE_RESULT" < "$APPROVED_PACKET"
```

The result is private. Console output includes only the phase, review requirement and pending serving status. Inspect each condition separately. The report never grants approval.

## Replayed checks

| Evidence | Review |
|---|---|
| Training progression | Require 16,384 → 65,536 → 131,072 → 262,144 → 524,288, ending at updates 8,834, 10,882, 11,394, 11,650 and 11,778. Include the 15,936 alignment update and exactly 10B positions. A prefix can identify a stopped stage. |
| Development | Recompute the 256 natural suffix rows and 40 bilingual trials. Compare to step 128 and every preceding stage. Require at least 14 region hits and two net exact answers per 20 per language and at most 2% short-loss regression in each of the four domains. Recheck 131,072 before leaving 65,536 and 262,144 when the primary boundary passes. Unrouted controls retain the net and loss checks. |
| Qualification | Recompute the worker's 20 warmups and 100 measured updates, check the eight-rank replay records and execution digest, and report the trainer's stable-profile headroom rule separately from development. Replay summaries cannot reconstruct the sampled optimizer states. Verify the worker's replay and execution artifacts independently. |
| Matched cost | Use the output of `training.audit.match` from the authenticated checkpoints. Verify checkpoint, stage, seed history, exposure, cumulative trainer clock, target overshoot and relative divergence against the lower observed hours. Report whether both cost checkpoints entered 524K. The worker records predeclared crossings. Its saved cumulative hours can include subsequent evaluation, so a crossing cannot be reconstructed from wall-clock samples alone. Scheduler accounting remains separate. |
| Serving | Use the precommitted efficient control at both batch sizes across all five spans. Report the 1.30× budget, p50/p95 costs and the 1.2 prefill-exponent target. Missing timings remain pending. |
| Controlled memory | Verify 200 disjoint sources per language and length across ten depth bins, reproducible offsets, unchanged prompts and feasible selected, shortlisted, nominated and retained page counts. Report net exact and region coverage per length. Separately verify 100 cases per language at 524,288 with evidence farther than 262,144 positions. |

## Inference

The 200M phase uses pairs at seeds 42, 43 and 44. The 1B transfer uses seed 45 and reports document uncertainty only. Report equal positions and matched GPU-hours separately. The latter is primary. The frozen paired evaluator checks ≥0.5% relative causal NLL improvement, ≥5 percentage points of net exact improvement, positive lower 95% bounds, at least two jointly positive seeds in confirmation, controlled region and net thresholds per language, short-language regressions and independent far recovery. Confidence intervals use 10,000 shared crossed seed and stratified document draws. The far-recovery bound measures the candidate's own net recovery. The paired difference is also reported.

Secondary endpoints must be registered with ID, basis, metric, domain, span, far-subset flag and direction. Secondary language effects use absolute control minus candidate NLL to preserve the sign under an arm exchange. Binary effects use candidate minus control. The proposed whole-seed sign-flip test assumes exchangeable paired signs under the null, enumerates every swap, retains ties and applies Holm across the full registered family at 0.05. With three pairs the smallest available one-sided p is 0.125 and two-sided p is 0.25. These tests cannot establish significance at 0.05. The bootstrap intervals are marginal descriptive intervals. A different inferential design needs prospective registration.

## CPU verification

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
  experiments/icml2027/confirmation/tests \
  experiments/icml2027/evaluation/tests/test_{decision,long_context,serving}.py
```
