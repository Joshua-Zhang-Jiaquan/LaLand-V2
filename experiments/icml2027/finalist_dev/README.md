# Finalist development comparison

This package converts verified seed-42 screen and continuation records into the input to [confirmation.selection](../confirmation/selection.py). Its outputs concern development only. It does not submit, stop, resume or discover jobs. No held-out or confirmation data is required.

## Audit of the available fields

| Origin | Available | Needed elsewhere |
|---|---|---|
| `ops.report.research` | Final checkpoint, release, source, recipe, profile, causal domain losses, net counts and final training and scheduler bills | Intermediate checkpoint hashes, exact trainer clock, input order and latency |
| `training.audit.receipt` | Payload hash, training cursor, post-update hours, recipe, consumed releases, replay | Chronology of all publications and independent evidence of a model load |
| `training.jsonl` and `cost.jsonl` | Committed updates, actual hours, publication events and attempt exits | A pause may have no development score. Intermediate 128-step scores may omit retrieval. |
| `evaluation.serving.measure` | One synchronized timing cell | A registered input, batch weighting and a wrapper for the same two comparison points on each arm |

Freeze the screen report before extending it. The continuation retains the run ID and frozen recipe. The original scheduled pin is 1.0 trainer H100-hour and may fall before step 512. Changing that field changes the resume identity. The trainer's external retention list protects *published* payloads. It does not introduce new saves.

## Prospective clock rule

Before continuation, register a lower threshold T above each screen's exit clock plus any per-arm teacher preparation. Allow at most 2% overshoot. For symmetric room around a nominal time C, use T = C / 1.01 before observing continuation performance. Retain the same T across arms. The matched clock is the post-update trainer H100-hours recorded in the checkpoint. It includes the validation performed before that reading and prior saves and attempts. Add the pinned teacher's step-128 preparation clock once. The student clock already includes teacher forward passes. Scheduler billing remains separate.

Select the first **published** step after 512 whose cumulative price reaches T. Include clean pause publications. Reject a missing payload or an observation outside [T, 1.02T]. The report shows the first update, the ordinary 128-step alternative and the actual publication separately. A later checkpoint cannot replace the first one based on a score. A pause below the lower bound is ineligible. Stop the comparison if clocks cannot be matched. Do not interpolate scores. A pause can also increase the cost of a later checkpoint through saving and resumption overhead.

## CPU reconstruction

Use an independently reviewed run inventory and the frozen training code. The authorized operator supplies the records. The functions below consume in-memory aggregates or authenticated bytes. No raw prompts, training rows, predictions or checkpoints belong in the repository.

1. Recompute `ops.report.research` and verify the endpoint with `training.audit.receipt`. Supply the 111 release hashes from `training.config.releases`. For a latent arm supply the verified teacher checkpoint sidecar. Use the same procedure at 512 and 2,048. The reviewer keeps the digest of each verified aggregate using `evaluation.long_context.digest`.
2. Compute the private serving manifest once from the approved development panel. Register a complete roster and up to four finalist IDs before extending. The optional `other` mapping covers legacy, failed and held non-finalists with separately reviewed audit digests. The registry owner verifies completeness against the ledger.
3. For a live estimate, call `records.progress` on a complete authenticated prefix ending in a newline. It estimates ordinary steps from the trailing 32 intervals, excluding scheduled validation/save boundaries. A save or interruption can change the prediction. This function has no role in scoring.
4. At a clean exit, reconcile both complete logs with `records.timeline`. Give the original file SHA-256 digests to this function. Unreconciled duplicate updates or ambiguous attempts stop the analysis. Inspect `bridge.schedule` promptly so the selected payload can be protected before pruning. Verify its sidecar and hash independently. Repeat the timeline audit after completing 2,048 updates.
5. Submit the verified private measurements to `bridge.review` only after recording the evidence digest externally. Confirm identical release, policy, source, order, screen history, teacher, timing workload and hardware. Verify the frozen model's embedded metadata and weights separately before loading. Digests establish consistency with reviewed records. They do not attest provenance or authorize a run.

```python
from evaluation.long_context import digest
from finalist_dev import bridge, clocks, profiler, records, reports

screen = reports.snapshot(report512, receipt512, releases,
                          expected_report=reviewed_report_digest, teacher=teacher_or_none)
estimate = clocks.forecast(screens, target=target_hours)
manifest = profiler.workload(approved_dev_panel)
lock = bridge.shortlist(screens, finalist_ids, manifest,
                        target_hours=target_hours, other=audited_nonfinalists)
# Record digest(lock) independently before starting continuations.
clock = records.timeline(training_bytes, cost_bytes,
                         expected_training=training_sha, expected_costs=cost_sha)
choice = bridge.schedule(lock, expected=registered, name=run_id, clock=clock)
# After independent verification of bridge.evidence_id(registered, measured)
outcome = bridge.review(lock, measured, releases, expected=registered,
                        expected_evidence=reviewed_digest)
```

The [fabricated two-arm packet](tests/fakes.py) illustrates construction. Each completed entry supplies `endpoint` from the 2,048 snapshot, `clock`, selected `matched` sidecar, `rescore` aggregate, and `serving` receipts for `positions` and `gpu_hours`. When the two checkpoints coincide, use the same endpoint evidence once, omitting `rescore` and the duplicate timing record. Record held and failed finalists explicitly with their audit digest and source checkpoint.

## Matched measurement

The public workload policy digest is `e29d3d506a35e906c5dc3d3e6ce544ecc839b36af477c6295d4dbba22f09aa15`. The independent private manifest additionally binds the five actual tensor hashes, seeds and timing settings, along with the implementation. Use the existing development panel and its four-domain ordering. Take the first 16,384 tokens for document 0 of each domain separately, then documents 0 and 1 of each domain as a single batch of eight. Each cell uses one warmup and five measured repeats. The served request consumes 16,128 tokens and emits exactly 256. The separate full-prefill pass stays outside the request price. Average the four batch-1 request GPU-seconds per emitted token, then equally weight that mean and the batch-8 rate. The ten-cell long-context confirmation grid remains separate.

On an authorized, isolated H100 call `profiler.measure(model, panel, checkpoint=sha, expected_workload=lock["serving_workload"])`. For each distinct earlier cost checkpoint, independently recompute the full 16K panel on eight approved ranks using `development.shard(model, root, rank, checkpoint=sha)`. Pass gathered parts to `development.aggregate(parts, checkpoint=sha)`. This recomputes the deployed 256 causal suffixes and 40 retrieval trials without an oracle. It also covers paused steps with no automatic validation. Keep case-level parts private.

The result provides equal-position and elapsed-cost comparisons for every completed iterative versus single-pass pair. Positive causal and net exact gains favor the iterative candidate. A request-time ratio below one favors that candidate. Ranking uses matched-cost causal NLL, then net exact and then request cost. Use `outcome["packet"]` and `outcome["selection_sha256"]` as the reviewed nomination evidence. No finalist score grants approval for confirmation.

## Verification

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
  experiments/icml2027/finalist_dev/tests \
  experiments/icml2027/confirmation/tests/test_selection.py \
  experiments/icml2027/evaluation/tests/test_serving.py
```

All tests use fabricated records or tiny CPU models. A real timing result requires the separately authorized worker.
