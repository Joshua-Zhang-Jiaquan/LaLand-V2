# MAIN-COST · One or two internal queries per predictive block

Freeze before measuring trained requests. Estimate the **serial CPU cost**
of the residual second query at fixed F2 weights. Follow the
[calibrated request protocol](../calibrated_latency/DESIGN.md) at source
`349fa4bc8d58bd305c23a9e919211ec413065049b38f65d56fb461f2b42d372e`.
Use the same authenticated step 11,778 F2, 10B positions, seed 42,
200,693,283 parameters, trained aligned pointer and ordinary development
terms. Never use confirmation cases, change weights, tune a gate or
start a training job here.

## Matched panel

Authenticate the entire 256-document 16K development archive, including
its source order and 16 exclusions. In each retained 60-document domain
take zero-based ranks 7, 21, 37 and 51. Accept the first 33 of the 256
suffix tokens, one by one. Each path scores the same 528 targets.
Maintain the original four-period crossover schedule. In slot j visit
domains (t + 2j) mod 4 for t from 0 through 3, numbered English, Chinese,
math and QA. For domain d add d+j modulo four to the sequence (0,1,3,2)
in table order. This balances every path by position and every directed
adjacency once per domain. Keep the four timed requests together.

| Path | Neural prompt | Joint index prompt | Internal queries per opening |
|---|---:|---:|---:|
| N4q1 | 3,840 | none | 1 |
| N4q2 | 3,840 | none | 2 |
| C16q1 | 3,840 | 16,128 | 1 |
| C16q2 | 3,840 | 16,128 | 2 |

Use one fresh reader per request. C16 keeps the eight original calibration
weights and disables the older adaptive control. At each step predict
before observing the target. Score that token, advance the posterior and
accept it once. N4 keeps just the same native neural forecast. The sparse
joint index is external to the two internal neural queries.

## Query accounting and identity

Use the frozen prepared F2 replica with CPU BF16 autocast, no automatic
cast caching, evaluation and inference mode, one thread and one example.
Pass explicit rounds through the same request-local QueryView for both
arms, including clean commits. The diagnostics argument incurs the same
kind of routing bookkeeping in both arms. Keep this overhead in scope.

The F2 writer is local. Its commit-only path skips the refiner. The
initial 3,840 tokens are one clean commit of 120 blocks. The first
prediction prepares one 32-slot block. Acceptance 32 commits the clean
block. Prediction 33 opens another block. Closing the request releases
the incomplete block. Never force an artificial prediction or flush.

| Neural cursor | Work | Refiner calls | Actual query projections for q1 / q2 |
|---:|---|---:|---:|
| 0 | Clean prefill | 0 | 0 / 0 |
| 3,840 | Open token 1 | 1 | 1 / 2 |
| 3,871 | Commit token 32 | 0 | 0 / 0 |
| 3,872 | Open token 33 | 1 | 1 / 2 |

Before each group of four clocks run both query conditions untimed,
q1 first in even slots and q2 first in odd slots. For each, run the
prepared neural crop in lockstep with an independent unprepared control.
Use the intact native F2 without overrides for q2. For q1 use the
original F1 reader constructed with F2 parameter storage by
`first_read.score.as_single`, also without overrides. Observe the actual
preparations, refiner and query projection calls of each reader using
temporary thread-local Python profiling. Check the cursor, block size,
mode, explicit or default rounds and counts above. Remove profiling
before timing. Parallel traces that prepare other blocks, including
terminal mutations, have different counts.

Require byte-for-byte equality of all 33 raw vocabulary vectors, pointer
IDs, valid bits, post-alignment pointer scores and keep/copy log terms
within each pair. Compute independent decisions using native projection
and direct scans of the strictly accepted prefix. Require each timed
path's native and calibrated forecasts and losses to reproduce its own
control exactly. Recheck calibrated target losses using independent
decimal products to absolute error at most 1e-10 nats. Both intact
aggregates must also match the archived N4 and C16 hits and NLL exactly.
Any error invalidates the comparison. Keep predictions and documents
private.

## Timing and analysis

Use the original serial request function and clocks unchanged. Count
borrowing a prepared reader, prefill, index creation, projection, greedy
choice, scoring, every acceptance and release. Exclude model load,
compilation, forced garbage collection, untimed checks, hashes, archive
I/O and one-time weight preparation. Report preparation separately.
Record cumulative process CPU and elapsed wall nanoseconds at prefill,
tokens 1, 8, 32 and 33 and after release. Report path medians and median
within-document q2/q1 ratios. Above one favors one query.

The two primary comparisons are **C16 CPU through eight and through
release**. For each use a two-sided 97.5% percentile interval and
require both a lower bound strictly above one and at least 12 strict
wins among 16 documents to report a timing advantage at that cut.
Resample four whole paired documents per domain with replacement for
10,000 draws, NumPy PCG64 seed 42, linear quantiles. Couple all cuts
and paths to these draws. Report pointwise 95% intervals descriptively
for the other C16 clocks, N4 control cuts, within-request increments
for opening token 1 (first minus prefill) and token 33 (33 minus 32),
and q1 minus q2 mean target NLL in each family. Report greedy accuracy.
The opening increments include full prediction and acceptance work.

This is a familiar 16-document CPU diagnostic. Budget decisions, free
generation quality, longer histories, GPU speed, cross-host variation,
other training seeds and generalization require separate evidence.
An inconclusive cost comparison gives no equivalence guarantee.
