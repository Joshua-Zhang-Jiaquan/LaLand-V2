# Timing the online inverse against a direct solve

[Quality admission](../ridge_inverse/README.md) · [Inverse implementation](../ridge_inverse/solve.py) · [Comparators](../ridge_cost/solve.py) · [Earlier timing](../ridge_cost/DESIGN.md)

The corrected online inverse I1 passed the numerical criteria for
the same fixed E scoring head as the direct solver. A rank-one
update carries the inverse across accepted tokens. It also introduces
an extra outer product, division and prompt inverse. Measure the total
CPU time of this implementation through scoring. Determine whether it
saves at least ten percent on the median history against E. Use I0 as
a simpler control with one fewer matrix-vector multiplication and C2
as the lower-cost comparator from the previous run.

## Frozen inputs and clocks

Use only the 64 familiar 16K F2 histories at step 11,778 in the same
order and numerical environment as the [quality study](../ridge_inverse/DESIGN.md).
Each has a prompt of 16,128 supplied words, a continuation of 256 words
and unit keys in 64 dimensions. The queries, candidate lists, O base
probabilities, E feature transform and E head weights remain fixed.
Repeat the input validation and compare the four signals, forecasts,
per-token losses, greedy outputs and correct indicators to their
frozen receipts before admitting any timings. Require a complete
preflight verification on all 64 histories. The reference C4 is
already known to be slower on the prior panel and is outside this
comparison.

For each history build and check the input once outside the clock.
Run each of the four paths separately, on one CPU numerical thread.
Create a fresh memory on each call. Do not share any prepared inverse,
prompt index or factorization between calls. Use the original FP64
implementations without diagnostics.

1. Start cumulative process CPU and monotonic wall clocks in integer
   nanoseconds just before the trace function. Charge validation,
   prompt construction including the inverse where applicable, all
   256 chronological reads, the three scores per listed candidate and
   all accepted-token writes.
2. Record both cumulative clocks again after the common E feature
   transformation and batched probability readout with greedy decisions.
   This second cut includes the entire first cut.

Recompute and authenticate all four outputs once more as a warm-up in
the first scheduled order for each history. After each timed call,
verify the trace, all forecast arrays and predictions outside the clocks.
Check input integrity at both ends. Stop on any mismatch. As in the
previous trial, disable Python cyclic garbage collection during warm-up
and measurements. Exclude tokenization, neural computation, projection
to unit keys, candidate generation, O, teacher forcing for evaluation,
loading, integrity checks, reduction and publication. Do charge the
actual writes of the supplied IDs.

These measurements concern the incremental cost after preparing common
inputs for this particular continuation. They cannot establish a GPU,
full-model, training or free-generation speedup.

## Matched order

Let path IDs 0, 1, 2 and 3 denote C2, I0, I1 and E respectively.
At zero-based history i and repetition j from 0 through 7, choose
the order as follows.

```python
r = (i + i // 4 + j) % 8
base = (0, 1, 3, 2) if r < 4 else (0, 3, 1, 2)
order = tuple((v + r) % 4 for v in base)
```

For each history each path occupies each turn twice and each ordered
adjacent pair occurs twice within repetitions. This count excludes
boundaries between repetitions. Each of the four interleaved domains
uses every order twice at each repetition number. This gives 2,048
timed calls plus the warm-ups. Retain slow trials. In the event of
an interruption preserve complete histories and repeat the entire
unfinished history. Disclose any interruption and its effect.

## Decision

Take the median of eight calls per path within each history, clock
and cut. Use those medians to construct paired ratios before taking
any across-history median, and count strict wins. Also report the
median and 95th percentile of times over histories. For each execution
position take the mean of the two matching calls in a history, then
the median over histories.

For each paired median ratio use a 95% percentile interval from 20,000
common PCG64 draws with seed 177313, with replacement, 16 whole
histories per domain. Use linear quantile interpolation, verify using
a separate implementation of the order and weighted ranks and require
two reductions to reproduce the same aggregate bytes.

The **only** primary comparison is I1/E on process CPU time through
score. Require the unrounded median ratio at most 0.90, its upper 95%
limit strictly below 1 and I1 faster on at least 48 of 64 histories.
Report I0/E, C2/E, I1/C2, I0/C2 and I1/I0 alongside that ratio at both
cuts on both clocks. All 23 remaining estimates are descriptive.
No secondary result can substitute for the primary decision. The
intervals reflect variability across these reused histories in this
session. A separate machine and load could yield different results.
