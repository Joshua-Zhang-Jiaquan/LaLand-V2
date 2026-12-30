# Phase C development handoff

This controller binds a reviewed shortlist to one eight-H100 development allocation. It uses
[Phase C intake](../phase_c_intake/README.md) to replay completed training and
[finalist_worker](../finalist_worker/README.md) for the only measurement plan it accepts.
It leaves training files and the original automatic development scores intact. It has no
confirmation, transfer, test, publication or follow-on launch mode.

## Private inputs and review

Use the same absolute private storage, pilot root, reviewed source checkout, admission ledger,
dispatch lock, raw training receipts and protected release directories as Phase C. Preserve all
files through final readback. This wrapper rechecks the local development panel and checkpoints on
each invocation, including replay. The worker's standalone verifier remains available for reviewing
a measurement packet alone.

From the repository root, set the existing controller environment. Keep every command's output
private. Set `PRIVATE` and `PILOT` to the reviewed absolute roots outside the checkout.

```bash
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
```

1. Reconcile every shortlisted arm, including each exit and any pause. For each eligible arm,
   independently record the `evidence_sha256` returned by the intake's terminal command and
   `evaluation.long_context.digest(nomination.linear.research(private, name))` for the 2,048-step
   aggregate. Use the same adapter for 512-step verification and use `nomination.linear.snapshot` for the original screen. This dispatches S16 without a subtraction audit and reuses the original readers elsewhere. The reviewed intake must include every retained sidecar digest in
   `evidence.retained`. Earlier receipts lacking that field fail closed. Never overwrite the
   original 512-step reports.
2. Sort completed arms by ID. Concatenate each arm's `evidence.checkpoints` relative to
   `PRIVATE` and the corresponding `evidence.pins`. For each arm, take the first published
   checkpoint crossing the registered clock, then step 2,048. Include a shared endpoint once.
   A protected off-grid publication counts, even if training did not score it. The clock includes
   the registered teacher charge and the existing 2% upper bound. A missing crossing cannot
   be replaced with a later, better-scoring checkpoint.
3. With `SCORE_ID` set to `score-finalists` or a reviewed suffixed ID, prepare the exact
   one-to-eight inputs with the shortlist's `serving_workload`. In this example Bash arrays
   `PATHS` and `PINS` hold the ordered absolute paths and payload digests.

```bash
python -m finalist_worker prepare --data "$PILOT" --workload "$WORKLOAD" \
  --checkpoint "${PATHS[@]}" --sha256 "${PINS[@]}" --out "$PRIVATE/locks/$SCORE_ID"
```

4. Verify the scoring release independently, including its origin and complete file manifest.
   Stage it through the existing release process. This controller only reads staged releases.
   The scoring worker, loader, model, training source, development modules and operations
   entry points must match the reviewed checkout. The scorer can have a different commit
   from the original training workers.
5. Create a private review object with exactly the following fields. The example uses placeholders
   for hashes and one complete arm. Use every shortlisted arm exactly once across the last two
   maps. Duration is the approved integer reservation in minutes.

```json
{
  "version": "phase-c-finalist-handoff-v1",
  "approval": "<canonical full nomination proposal digest>",
  "shortlist": "<proposal commitment>",
  "id": "score-finalists",
  "minutes": 90,
  "commit": "<64-character scoring release commit>",
  "release": "<file SHA-256 of scoring files.sha256>",
  "plan": "<plan_sha256 printed by prepare>",
  "terminals": {
    "<arm>": {"evidence": "<terminal evidence_sha256>", "report": "<canonical final report digest>"}
  },
  "exceptions": {}
}
```

For a reviewed failure or hold, use an exception keyed by the arm ID with exactly `id`, `status`
(`held` or `failed`), `audit` (independent review digest) and `from_checkpoint` (the locked
512-step digest). At least one complete arm is required. The operator must witness the audit,
the status and the reason for every exception separately. A hash alone cannot establish those
facts. The regular selection rules still apply to the remaining arms.

Use `evaluation.long_context.digest` on parsed JSON objects for canonical commitments. Record
the review digest independently as `REVIEW` and stage its exact object at
`$PRIVATE/locks/phase-c/$REVIEW.json`. Preserve the existing full nomination proposal there too.
File SHA-256 values apply to the actual bytes, including whitespace.

## One guarded allocation

```bash
python -m phase_c_handoff --private "$PRIVATE" --pilot "$PILOT" preview --review "$REVIEW"
python -m phase_c_handoff --private "$PRIVATE" --pilot "$PILOT" operation \
  --review "$REVIEW" --operation "$OPERATION"
```

Between commands, independently verify the returned `operation` object, including its release,
ordered checkpoints, exact work plan, terminal map, exception audits, observer, common cases,
shortlist and reservation. Record its canonical digest as `OPERATION` and stage **only the nested
operation object** at `$PRIVATE/locks/phase-c/$OPERATION.json`. Both commands run locally under
the dispatch lease and make zero scheduler calls. They cannot certify available capacity.

Only after explicit approval for that one operation, append **`--dispatch`** to the second
command. That path checks the [inventory](../phase_c_intake/reservation.py) before and after preparing the request. It reconciles peers including restarts, checks the 32-card ceiling and evaluation
and overall hour budgets, then binds approval to the request and ledger. It reserves the exclusive
marker `locks/phase-c/score-active.json` before creating the first attempt. Any earlier finalist
score spec, marker, existing output or uncertain dispatch blocks another attempt. Preserve all
partial writes and investigate failures manually. The lease protects cooperating controllers.
Never-observed scheduler omissions, outside submissions, and changes by another writer after
the checks remain possible. Protect the reviewed files and source through job closure.

## Independent readback

Reconcile the single allocation's successful scheduler closure and exit. Independently witness
the worker's printed `complete_sha256` as `COMPLETE_SHA`. Keep the raw shards and serving records
private. The command revalidates the request, ledger, checkpoint map, ordered panel commitments,
eight-rank aggregates and synchronized serving measurements.

```bash
python -m phase_c_handoff --private "$PRIVATE" --pilot "$PILOT" replay \
  --review "$REVIEW" --operation "$OPERATION" --receipt "$COMPLETE_SHA"
```

Both the training endpoint and replay must use the same checkpoint, decoder, scoring conventions,
16K panel, 256 natural suffix records and 40 bilingual retrieval records. The report gives signed
rescore minus automatic deltas in nats for all four domains at 4K and 16K and the equal-domain
causal mean. It also gives count changes for original exact, evidence-removed exact and their
difference in English and Chinese. Each count must agree exactly, even when the net change is zero.

The absolute **1e-6 nat** tolerance serves only to reconcile identical scoring conventions. A larger
difference or any changed count holds the packet with `hold_for_reconciliation` and exit code 2.
Review scoring order, precision, source and receipts. A discrepancy makes no decision about
model quality. Structural or identity mismatches raise an error. Equal aggregates can still hide
opposing within-domain changes. The case commitments establish matching inputs and the count
checks compare aggregates. Secondary linked diagnostics stay separate.

On agreement, the internal `bridge_sha256` covers the rows used by the existing ranker. The complete `evidence_sha256` binds those rows together with the ordered operation, completion pin, scheduler ledger, charge, terminal score differences and worker record. It is the digest of the first consistent replay without the status and evidence_sha256 fields. Only this complete commitment is accepted by the operator. Any change requires a new review.

Review the returned `evidence_sha256` independently together with this operation,
completion receipt, signed deltas and ledger commitment. Repeat the same replay command with
`--evidence "$REVIEWED_EVIDENCE"` to invoke the original
[development review](../finalist_dev/README.md). The bridge keeps the automatic step-2,048
score, uses the independent rescore for a distinct cost checkpoint, and uses matched serving
measurements. The result is development evidence requiring review. No promotion follows.

Scheduler charges cover all eight H100s throughout the allocation, including the seven idle ranks
during serving. The reported worker interval excludes startup and teardown and must fit within
the scheduler interval, allowing one millisecond of truncation. Keep the scheduler bill authoritative.

## CPU verification

```bash
nice -n 15 python -B -m pytest -q -p no:cacheprovider experiments/icml2027/phase_c_handoff/tests
```

The synthetic suite supplies an in-memory scheduler, artificial checkpoint and score records,
and sequential rank fixtures. It exercises actual intake logic, plan preparation, receipt writing,
readback and selection. The approved intake supplies the retained map in the synthetic suite and
in production. No tests run a model,
contact a real scheduler or read campaign data.
