# Offline closure for the six 10B training arms

This reader reconciles the three seed pairs at both training budgets. It opens training
artifacts, checkpoint payloads and the development records used by the existing stage gates.
It never opens a held-out panel, runs inference, contacts a scheduler or grants promotion.
Use a CPU environment with read access to the original training artifacts and the approved
source release. Keep the files immutable during replay. No account password or API key is needed.

## Independent inputs

Prepare a reviewed JSON object with exactly the following fields. Its externally witnessed
SHA-256 is over sorted compact JSON with no final newline, using
`long_training.contract.digest`. Keep this pin separate from the file.

| Field | Operator supplies |
|---|---|
| `version` | `paired-closure-v1` |
| `registered` | The externally registered, case-free intent digest |
| `registration` | The approved registration packet digest |
| `approved` | The independently approved six-run lock digest |
| `runs` | Each of the six registered IDs maps to exactly `permit` and `boundary`, the final continuation permit digest and the independently reviewed 524,288 boundary receipt digest |
| `crossings` | Keys `42`, `43`, `44` each map to a [crossing witness](../phase_d_parent/replay.py) |

Each witness has `lock` equal to `approved`, integer `seed`, and `arms` with `candidate` and
`control`. Each arm has `step` equal to 11778, terminal payload `sha256`, registered trainer
clock payload `crossing_sha256`, and `release` mapping `parent16`, `parent65` and `staged`
to the same approved release SHA. If the clock crosses on the final update, both checkpoint
pins must coincide. Use the original cost pin even when it misses tolerance.

The approval vault holds the canonical registration, lock and six terminal permits under
their digest filenames ending in `.json`. The results root has the original `parent16`,
`parent65`, `preflight` and `staged` trees for the same authorization. Every terminal boundary
authenticates the ordered pre-cost history through its `packet_sha256`. The reader replays
the original training gates, qualification receipts, pauses, physical orders, preflight and
work traces. It also verifies the native training-hour crossing in each pair.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m paired_closure --vault "$PRIVATE/locks/phase-d" \
  --results "$PRIVATE/pairs/$AUTHORIZATION" --review "$REVIEW" \
  --expected "$REVIEW_SHA" --out "$NEW_REPORT"
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider experiments/icml2027/paired_closure/tests
```

## Output and scope

The new report contains training-only `comparisons` in registered seed order, measurement
digests, and the results of `evaluation.decision.training_match`. Inspect `all_matched`,
`within_cost_target` and `matched_524k_exposure` separately. A pair can match in hours
and exposure band before reaching the final width. Matrix work counts measured operations.
The matching clock is the checkpoint's cumulative trainer H100-hours. Exit time is reported
separately. Teacher preparation, preflight and scheduler charges remain separate accounts.

The Python API `paired_closure.export.replay(vault, results, review, expected=pin)` returns
`closure.report` and the private in-memory `closure.histories` required by
`confirmation.contract.histories`, which it calls before returning. Only `closure.report` is
case-free. Never serialize the complete object. A later authorized review must recompute
these histories and reconcile their digest before adding any separately measured results.
This audit provides no evidence of held-out quality or serving speed.
