# What does a shorter neural input save with the full sparse index?

**Prospective CPU comparison.** Use the fixed F2 endpoint at step 11,778
after 10B positions, the [historical CPU reader](../first_latency/DESIGN.md)
and generated token IDs. The [ordinary development experiment](../ordinary_backoff/DESIGN.md)
uses parallel teacher-forced likelihoods. This experiment clocks the actual
request path on the same lengths. The scores and times answer different
questions. No training, sealed benchmark or standalone 524K launch.

## Four paths

Use a fresh request on one CPU thread, batch one, BF16 autocast without
parameter caching and the same FP32 checkpoint. Every path visits the
trained pointer and computes a greedy decision before committing the same
externally supplied ID. All paths use the same native normalization and
token-level projection shape. The full prompt has 16,128 IDs. The short
prompt is its last 3,840 IDs. No call can inspect a future accepted ID.

| Code | Neural prefix | Index prefix | Forecast |
|---|---:|---:|---|
| N4 | 3,840 | 0 | Native |
| N16 | 16,128 | 0 | Native |
| A4 | 3,840 | 3,840 | Adaptive |
| A16 | 3,840 | 16,128 | Adaptive |

Use the trained pointer with a native sparse greedy projection for N4
and N16. A4 and A16 include the [four-ID index](../suffix_packed/README.md),
the [short index](../short_index/README.md), ordinary keyed tracking and
adaptive prediction, including the adapter’s auxiliary comparisons.
Use the same horizon of 256 on both adaptive paths. Prebuild both C++
libraries. Allocate and populate new indices inside each timed request.
Scores update only on the preceding accepted IDs. Include all sparse
updates. Measure initial setup and prefill, time through the first accepted
ID, and time through eight IDs. Total stops before closing the request.
Exclude file access, model loading, compilation, signatures and forced
garbage collection. Time both process CPU and wall clocks.

## Fixed controls

Use the seed 42 [two generated prompts](../first_latency/__init__.py)
and their original eight accepted IDs. Add a third condition by copying
only the final three prefix IDs into positions 45 to 47 of the absent
prompt. The N4 prefix and targets stay identical across cases. At the first
prediction the longer index sees respectively a full hit, a three-ID match
without a full hit and a complete miss. The short index sees no initial hit.
Verify all three patterns before measuring. All cases contain artificial
recurrences, with no claim of representing natural text.

Before collecting times run all four paths in each case. Check A4 and A16
against a separate uncompressed index execution. Their native greedy IDs
and native accepted-token scores must agree with N4. Require the same
greedy decisions and per-token scores throughout all repetitions of each
case and path. Collapse output signatures to commitments for reporting.
Generated tests separately cover free running with the adaptive decision.

Use four passes over the cases in the order full match, short match, miss.
For each case and pass rotate a balanced four-way order. The four orders
are N16–A16–N4–A4, A16–A4–N16–N4, A4–N4–A16–N16 and N4–N16–A4–A16.
Each path occupies every position once per case. All 48 requests remain
in the analysis. No selective repeats based on time.

## Interpretation

Report medians, paired ratios and ranges over the twelve blocks. For the
primary estimate take the median of within-block N16 time divided by A16
time through eight predictions on the CPU clock. Use 10,000 paired resamples
with replacement within fixture, PCG64 seed 42, percentile 95% limits.
A lower bound strictly above 1 supports a saving on this generated workload.
Report wall time and all other comparisons descriptively. Paired repeats
are timing samples, not independent prompts. If the effect is unresolved,
retain that outcome. No H100 serving, long generation, batch-eight or
generality claim follows. The training plan’s end-to-end serving gate stays
open regardless of the result.
