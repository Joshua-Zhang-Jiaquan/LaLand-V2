# Iterative reader v1

Does updating the query improve autoregressive language loss and exact recall at a matched cost? Compare A4 with A2 for the second read and A3 for feedback. The historical [38 screens](../../../results/icml2027/LATEST.md), their trainer identity and the original finalist release remain unchanged. The baseline is the flat lexical S30 model. Hierarchy and token diffusion stay outside this comparison.

## Run the development checks

Use the repository root, a single CPU thread and synthetic tests. Inventory generation constructs the 200M models on the meta device. It neither submits jobs nor opens data.

~~~bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q -p no:cacheprovider experiments/icml2027/iterative/tests
python -m iterative.campaign
~~~

| Arm | Difference | Parameters |
|---|---|---:|
| A0 | Original S30, two local updates | 200,198,305 |
| A1 | One update, projection in place of an extra memory read | 200,239,265 |
| A2 | One adaptive read | 200,239,265 |
| A3 | Two reads, same query | 200,239,265 |
| A4 | Two reads with feedback | 200,239,265 |
| A5 | Four reads with feedback, conditional | 200,239,265 |
| A6 | Two continuous latent denoising updates | 200,239,265 |
| A7 | Two deterministic updates with the same teacher | 200,239,265 |
| A8 | Two independent cells initialized identically | 200,521,345 |

All arms initialize the full S30 stack first under seed 42. They inherit its right-shifted decoder, initial prefix plan, FP32 additive scan, correction for exact pages, lexical routing and gated token pointer. A0 accepts a strict S30 state dictionary. The extra reads reuse a single immutable partition per 32 positions. It contains the last completed page and up to two earlier pages, each 16 tokens. A positive feature map contracts the rotated query with the corrected state. Empty reads contribute zero. A3 repeats the contraction even when the query is fixed. The update uses the S30 gated cell and a direct memory residual through its learned gate. A4 generates the next query from the resulting latent and the projected plan. Only completed clean blocks write to the index. The physical storage census in local.archive_bytes counts archive, lexical postings, local KV and recurrent allocations separately. The archive grows with context.

A6 starts from stateless unit Gaussian noise keyed by row and absolute slot. It predicts the clean latent and follows a cosine DDIM path. A6 and A7 both request the original trainer's diffusion teacher interface. Only positive latent_noise selects denoising. Both minimize the same mean per-step squared error against a detached, normalized projection from the frozen step-128 teacher. Training uses 0.95 plain CE, 0.05 answer CE, zero router weight and, for A6/A7, 0.01 auxiliary weight. Target extraction is inside measured updates. Add the teacher preparation cost once per supervised arm with review.bill when matching scientific costs. The actual scheduler ledger already includes the historical job.

## Development procedure

1. Complete the [original eight-checkpoint handoff](../phase_c_handoff/README.md), including independent evidence review. A discrepancy holds the campaign. Keep the signed comparison, original operation and output outside Git. The measurement plan is pinned in campaign.py.
2. Have the operations owner reconcile running, queued and restarting jobs with the [shared guard](../dispatch_guard/README.md). This also records scheduler closures needed before restart. Freeze the reviewed Git commit with ops.controller.freeze. Use a checkout pinned to that commit throughout its runs. The immutable snapshot and the private manifest bind the trainer, loader, recipe and observer.
3. Construct each configuration with campaign.design(arm, steps, repair=None, cycle=1). Start at 120 updates. Pass (config, minutes) pairs to review.prepare, along with the verified score packet, independent digest, operation, source commit and release hash. Supply the ordered list of private development layout digests and one list of selected [arm, repair] pairs per cycle. The first cycle can use the original development panel. Additional layouts must be newly reviewed between cycles. The fixed original monitor remains comparable across runs. Each extra layout requires separate scoring before selection.
4. Independently review the returned object and record its canonical evaluation.long_context.digest. Stage it exclusively under the private locks/iterative-v1 directory as DIGEST.json. Preview with iterative.operator.execute(private, pilot, digest, config, minutes). Only the operations owner can invoke the same reviewed operation with dispatch=True. Each operation counts one priority-4 eight-H100 worker. Keep the full pilot ledger and component budgets under the same lease and 7,500-hour ceiling. Reconcile ambiguous receipts before any further attempt.
5. Inspect the replayed second update and the 20-warmup, 100-measured-update hardware profile. Check gradients, board memory, execution trace, numerical mass checks and resume identity. Prepare a new review at 512 only after qualification. Keep the optimizer horizon and row order fixed. The A5 condition is strict joint improvement by A4 over A2 at 512 on paired development NLL and bilingual net exact count. This is a screen. Confirmation requires matched cost.
6. Extend at most four reviewed configurations per cycle to 2,048. Test one repair per comparison. Use slots for token-level attention, span for continuity within one evidence page, split for separate recent and distant gates, or local for a gated 256-position causal mixer before the clean page writer. Revise feedback or execution cost only with a new version and fresh measurements. End development after three cycles or earlier if gains fail to reproduce.

## Evidence required to advance

Use evidence.intervene on paired development prefixes to collect live, disabled-memory, disabled-feedback, disabled-pointer and forced-page outcomes. Never mix oracle and deployed scores. Use evaluation.long_context.score_context on annotated documents and keep the suffix fixed. Supply each row's domain and the independently registered ordered document identities to evidence.context_effect. The intervention effects still require scientific review.

Before admitting the three pairs, run evidence.confirmation_window with all six projected trainer clocks, exposure bands and one frozen target. Use the [registered stages](../../../PLAN.md) and [boundary checks](../confirmation_training/README.md) including 131K readiness, replay, at least 14/20 region hits, two net recoveries per language and at most 2% short-context loss regression. This development worker cannot launch confirmation or transfer. Freeze the winning iterative reader and strongest eligible single-pass control only after the evidence supports proceeding.

The internal review reuses evaluation.decision for seed/document bootstrap, 10,000 draws, joint seed wins, 0.5% NLL and five-point recovery gains, language-specific floors and evidence strictly beyond 262,144 positions. Require positive lower bounds on intact context against all three counterfactuals. Inspect all paired serving times against 1.30× and target prefill exponent at most 1.2. Three training seeds give weak information about run-to-run variation. Confirmation is 60B positions at seeds 42–44 and requires separate review before a 20B-position 1B pair at seed 45. Any further stage requires separate funding.

The [external comparison](COMPARISON.md) has its own reference, statistics and cost gates. No result here establishes superiority over Qwen or supports a submission decision.

## Operator commands

Keep the batch, ticket, reviewer pins, logs and previews outside Git under private permissions. Use the package imports from the exact training commit, including when the reporting scripts come from a later checkout. The scripts do not edit the training snapshot. With the paths set as above, set `OPS` to the absolute path of the checkout containing these scripts.

Prepare a private JSON object with the following fields.

| Field | Source |
|---|---|
| commit, release | Reviewed training commit and SHA-256 of its files.sha256 |
| packet, packet_pin | Reviewed development replay and its independently verified canonical digest |
| operation | Original approved scoring operation |
| layouts, extensions | Ordered layout digests and selected pairs per cycle. Start with a single empty list of pairs. |
| jobs | One to four objects with arm, steps, minutes and optional repair |

~~~bash
umask 077
python "$OPS/scripts/icml2027-iterative-operation.py" --private "$PRIVATE" prepare "$REQUEST" > "$BATCH"
~~~

Read the complete proposal, independently verify the ticket digest and inspect the release, recipe, next attempt and costs. Supply that digest as REVIEW. Use one ID from configs per operation. Running the next command stages the approved ticket exclusively if absent, reads the live scheduler and prints a preview. It never creates a job. The operations owner can append `--dispatch` once for the same reviewed worker after checking the preview.

~~~bash
python "$OPS/scripts/icml2027-iterative-operation.py" --private "$PRIVATE" worker \
  --pilot "$PILOT" --review "$REVIEW" --id "$ID" "$BATCH"
~~~

Reconcile the ledger after exit. Review the observations before starting any continuation. The read-only exporter checks the active endpoint and all prior allocations for each named arm. It expects models at the same step in cycle one. Identify a single repair with the arm and repair name, for example `A4-slots` or `A4-local`. The profile covers only updates 21 to 120. The maximum gradient spans the entire observed training trace. Trainer time includes the student run and the cost of executing any teacher. Scientific time adds that teacher's original preparation cost. The scheduler column counts the actual student allocations.

~~~bash
python "$OPS/scripts/icml2027-iterative-review.py" --private "$PRIVATE" \
  --commit "$COMMIT" --steps 120 A0 A2 A3 A4
~~~
