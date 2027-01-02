# Calibrated requests on ordinary text with one prepared F2

Freeze this comparison before measuring any trained request. The
[earlier adaptive study](../adaptive_latency/DESIGN.md) used generated
prompts, eight supplied tokens and uncached casts. The [calibration
study](../calibrated_cache/TABLES.md) used parallel likelihood scoring.
Neither directly measures the cost of serial calibrated prediction on
ordinary text. Evaluate a reusable CPU model with identical preprocessing
and precision in all four paths. One batch, one CPU thread, no GPU,
training, independent held-out evaluation or standalone 524K job.

## Fixed panel and request order

Use the original 256 authenticated 16K inputs and the step 11,778 F2
endpoint, 10B positions and one seed, 42. Require the full archived 4K
terms, reductions, original source order and all 16 exclusions of the
[ordinary study](../ordinary_backoff/DESIGN.md). In each 60-row retained
domain take zero-based indices 7, 21, 37 and 51, one member from each
of four distinct pairs. Use the first 33 of the 256 suffix IDs, for 528
accepted tokens per path. Every document is familiar development text.
No substitutions, selection or tuning.

| Path | Neural prefix | Index prefix | Greedy forecast |
|---|---:|---:|---|
| N4 | 3,840 | 0 | Native |
| N16 | 16,128 | 0 | Native |
| C4 | 3,840 | 3,840 | Calibrated |
| C16 | 3,840 | 16,128 | Calibrated |

For round j from 0 to 3 use the j-th selected index in each domain.
Visit domains in order (t + 2j) modulo four for t = 0 through 3 in
English, Chinese, math, QA numbering. Number paths in table order.
Add domain number plus j to the order (0,1,3,2) modulo four.
This balances every path at each position and ordered adjacency across
the 16 blocks. Keep all four timed requests for one document together.
Never give a target to the predictors before their greedy decisions.

## Correctness before timing

Freeze the historical reader in evaluation mode. Under inference mode
and CPU BF16 autocast with automatic cast caching disabled, prepare
one isolated reusable copy with the [frozen reader](../frozen_reader/README.md).
Compile the [joint index](../joint_postings/README.md) once. Include
the trained pointer everywhere. Require the same native normalization
and tie rule. Use the [streaming session](../joint_reader/README.md)
with the original adaptive control disabled. C4 and C16 allocate a
fresh index and start with empty posterior histories on every request.

Before each block run untimed N4 and N16 on the original model. The two
timed native requests must reproduce their respective greedy forecasts
and accepted-token losses exactly. Both calibrated requests must reproduce
N4's native outputs exactly. Check their accepted-token losses against
independently scanned postings and a direct high-precision probability
product with absolute tolerance 1e-10. Check all positions including the
33rd after the first clean block commit. These serial scores need not
equal prior block-parallel scores bit for bit. Stop on any mismatch.

## Clocks

Time preparation separately. For each timed request start before
borrowing a fresh reader, include prompt prefill, index creation where
needed, projection, greedy choice, scoring of the supplied ID and every
acceptance. Record cumulative time after prefill and after tokens 1, 8,
32 and 33. Also include reader and index release in a final total.
Untimed checks, initial model loading, library compilation, forced garbage
collection, digest calculation and file I/O stay outside request clocks.
Report process CPU time and wall time separately. CPU time compares
local work. Wall time also includes scheduler contention.

## Paired summary

For each path report median cumulative times. Report median within-block
N16/C16, N4/C4, C4/C16 and N4/C16 ratios. Above one favors the denominator.
For N16/C16 show counts faster and domain-stratified bootstrap intervals
using 10,000 paired resamples with NumPy PCG64(42), four draws with
replacement in each domain. Use two-sided 97.5% percentile intervals
on the two primary CPU ratios through eight and total through 33 including
release. Require a lower limit above one and a strict win in at least
12 of 16 blocks for each separate advantage. Treat other intervals as
pointwise 95% descriptions. Include the same-model setup cost, persistent
weight and index bytes separately. Report mean serial NLL and greedy
accuracy as descriptive checks only. Timing resamples cannot capture all
machine variation or turn a single CPU host into a deployment benchmark.
There is no decision about training, method selection, free generation,
GPU throughput or generalization.
