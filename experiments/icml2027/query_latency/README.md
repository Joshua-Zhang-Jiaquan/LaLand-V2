# MAIN-COST · Serial cost of the residual second query

[Registered design](DESIGN.md) · [Original C16 clocks](../calibrated_latency/README.md) · [Single-reader control](../first_read/score.py)

Use this experiment to estimate how much serial CPU time changes when
F2 stops after its first internal read. Both arms retain the trained
pointer, the same weights and the full 32-slot decoder. The C16 arms
give the neural reader the last 3,840 prompt IDs and the joint postings
index all 16,128 IDs. N4 keeps the same neural crop without the external
index. Each new request starts with fresh history. Use only the same
16 familiar development documents and their 33 supplied continuations.

## Measured result · January 2

**Neither of the two primary CPU comparisons resolved a speed benefit
for one query.** F2 opened two blocks on each 33-token continuation.
Cutting four query projections to two left all 33 prediction, scoring
and acceptance steps in place. The experiment cannot distinguish a
small effect from measurement noise.

| C16 CPU cut | Median q2/q1 | Paired 97.5% interval | q1 faster |
|---|---:|---:|---:|
| Through prediction and acceptance 8 | 0.982514 | [0.947234, 1.017267] | 6/16 |
| Through release | 0.985400 | [0.977784, 1.004775] | 6/16 |

These ratios are medians of paired ratios. A value above one favors
q1. Both require a lower bound above one and 12 strict wins. For C16,
q1 scored 219/528 versus 218/528 with intact F2. Mean q1 minus q2 loss
was −0.000648 nats with a descriptive interval of [−0.002324, 0.001039].
The [longer prediction panel](../query_profile/README.md) addresses
quality on other cuts. Neither result establishes equivalent predictions.
The transferred external reader was absent from these clocks.

[Aggregate](result.json) · [All clocks and losses](TABLES.md)

Run from `experiments/icml2027` to regenerate the public table.

~~~sh
python -B -m query_latency.table query_latency/result.json \
  --sha256 80e250d4aa47480a7c76061227eb11ceb9382271d1d85312f87976a330f79321 \
  | cmp - query_latency/TABLES.md
~~~

The [protocol](DESIGN.md) and measurement code were frozen at
`7c384bc`. During capture the first worker exited by signal and two
later attempts stopped under shared memory pressure. One launch lacked
initial headroom. The three captures that saved complete groups supplied
10, 4 and 2 documents. Each retained group contains all four requests.
The table includes those three preparations. Times exclude failed work
and wall times include host contention. These clocks describe the
retained requests on one host.

Receipt replay reproduced the aggregate byte for byte. A separate
calculation used bootstrap document frequencies and weighted order
statistics to reproduce all 32 paired time ratios and intervals, 48
absolute medians, both loss differences, hit counts and decisions.
The per-document receipts remain private.

## What changes

The shared [query view](../read_time_131/__init__.py) passes one explicit
round count to **both** preparation and commit on the private F2 request.
This also enables the same routing diagnostics on both paths. The
prepared replica, immutable reader guards and model methods stay intact.
Treat these as matched timings within this run. The earlier measurements
did not have the same diagnostic overhead.

The [local writer](../architecture/network.py) skips refinement on
commit-only calls. Prefill ingests 120 clean blocks with zero internal
queries. Prediction 1 opens a block and performs one or two queries.
The next 31 accepts reuse that proposal. Acceptance 32 makes a clean
commit with zero internal queries. Prediction 33 opens a new block and
performs one or two queries. Release discards the partial block. Thus
each complete request uses **two or four internal query projections**.
The external calibrated index still performs 33 prefix searches per
C16 request. A parallel trace that also prepares a terminal mutation
would count different work.

Before each four-request group the
[observer](meter.py) checks actual calls in both independent and
prepared readers. It uses Python profiling only on the current thread,
rejects an existing profiler and removes itself before timing. It
observes the F2 refiner's query projection specifically, separate from
the planner's projection. The q1 reference uses the original one-round
architecture with F2 weights. The q2 reference uses the untouched F2.
Both retain FP32 source storage under BF16 autocast. All prepared paths
share one version-checked frozen replica. Untimed controls verify raw
neural bytes and scan the accepted prefix directly. Every measured
decision and accepted loss must match the corresponding control.

## Generated checks

Run from `experiments/icml2027` in the same CPU environment as
`calibrated_latency`. The ordinary tests use NumPy and Python only.
They exercise the query meter, an extra projection with unchanged
predictions, signed zero and pointer corruption, direct calibration,
document pairing, missing or reordered records, interrupted capture,
confidence intervals and public schema. A generated tiny network can
exercise the complete C++ postings and BF16 path separately. Neither
test creates a valid trained-model report.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s query_latency/tests -v
python -B -c 'from historical_reader import launch; launch(["-m","unittest","discover","-s","query_latency/tests","-p","model_fixture.py","-v"])'
~~~

## Authorized private development measurement

The original [capture instructions](../calibrated_latency/README.md)
describe the seven input directories. Supply canonical absolute paths.
Choose a new private `TIMINGS` directory outside the checkout and all
input directories. Keep the receipts and both outputs separately
outside that directory. The launcher verifies the historical reader,
single-thread runtime, compiler, joint library, checkpoint, ordinary
terms and source order. The header binds these inputs, the design bytes,
the upstream code inventory and all direct package Python sources.
A runtime mismatch or later code edit prevents continuation.

~~~sh
set -euo pipefail
umask 077
args=(--root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT" --ordinary "$ORDINARY"
      --shared "$SHARED" --primary "$PRIMARY" --base "$BASE" --private "$TIMINGS")
driver='from historical_reader import launch; import sys; launch(["-m","query_latency.run",*sys.argv[1:]])'
python -B -c "$driver" "${args[@]}" > "$CAPTURE" 2> "$RECEIPTS"
receipt=$(awk '$2=="verified" {v=$3} END {sub(/^receipt=/,"",v); print v}' "$RECEIPTS")
test "$receipt" = "$(cd "$TIMINGS" && sha256sum bind.json query-*.json | sha256sum | cut -d' ' -f1)"
python -B -c "$driver" "${args[@]}" --replay --receipt "$receipt" > "$REPLAY"
cmp "$CAPTURE" "$REPLAY"
sha256sum "$CAPTURE"
python -B -m query_latency.table "$CAPTURE" --sha256 "$PIN"
~~~

Use an independently recorded SHA-256 for `PIN`. For a stopped capture,
verify the exact durable prefix against the externally witnessed receipt.
Resume with the same arguments and `--receipt "$receipt"`, omitting
`--replay`. Save a new external receipt log. If the process stopped
between linking and readback, validate the planned receipt for that
exact file before resuming. Refuse unwitnessed files or a broken prefix.
Retain completed four-request groups and the setup cost of every process
that completed at least one new group. A partial group carries no receipt
and repeats in full.

Replay reauthenticates input bytes and every archived block. It checks
control membership, counts, observed choices and scores, decimal
calibration, intact aggregates, clock ordering, setup boundaries and
paired reductions. It does not rerun neural emissions or clocks. Full
logits are compared in memory during capture and only a digest is
retained per control. Keep document tokens, case traces, neural digests,
paths and logs private. Only the verified aggregate and table are
publication candidates.

## Interpretation

The two primary cumulative process-CPU ratios are C16 q2/q1 through
eight and through release. Above one favors q1. Check the two unrounded
97.5% lower bounds and 12-win criteria separately. The other intervals
describe timing or loss differences. Marginal openings include full
neural decoding and scoring. CPU clock noise can exceed the cost of two
extra projections in 33 supplied steps. Report unresolved effects as
such. One host, one seed, short forced continuations and familiar text
cannot settle training cost, free generation quality, GPU serving,
unseen examples or a 524K context claim.
