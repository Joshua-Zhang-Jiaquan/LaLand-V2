# Neural span and query cost with matched attention

Repeat the [131K generated timing comparison](../read_time_131/DESIGN.md) on the prepared reader with [native attention dimensions](../aligned_time/DESIGN.md). This follow-up asks how much CPU time the longer neural state and second evidence query add when each request preconverts its weights and reuses the causal decoder cache. All priors are known. No training, new checkpoint, task selection, held-out access or standalone context test is part of this comparison.

Use the authenticated cycle-four F2 at the 131K boundary, step 11,394 and seed 42. CPU, batch one, one thread, inference mode, BF16 autocast with the parameter cache disabled. Every timed request starts with a fresh replica through `aligned_time.session.prepared` and uses `incremental=True`. In all four paths the projections and FFN see one slot per decision. The grouped attention retains 32 query slots per head and 80 key columns with causal padding. Keep the original 131,072-ID lexical horizon, zero initial posterior log odds and all 130,816 prefix IDs in the index.

| Path | Neural prefix | Queries per block |
|---|---:|---:|
| A | 65,280 | 1 |
| B | 65,280 | 2 |
| C | 130,816 | 1 |
| D | 130,816 | 2 |

## Numerical gate before timing

For each path and each of the registered generated prefixes, run an independent historical `read_time_131.Session` and a fresh prepared candidate on the same 64 forced successors. The repeated input must activate the remote match on every decision. The clean input must have zero matches. Recompute postings from the visible IDs only and reconstruct the neural and posterior probabilities with the separate dense FP64 check. Require exact agreement on all ordered vocabulary logits, pointer support, pointer and gate terms, postings, prior odds, decisions and losses. Verify all absolute and neural cursor positions and both clean committed states. Compare the repeated step signatures to the archived same-path results. Also reproduce the archived full-context two-query trace on each input.

Record projection row counts by operation, query counts, parameter conversion counts, replica tensor storage and per-block local KV scratch. Reject a failed comparison before timing. Keep dense arrays, IDs, per-token observations and weights out of the report. No numerical agreement claim extends beyond these inputs and this software and hardware combination.

## Timing and analysis

Only the repeat fixture enters the timing loop. Exclude one complete ABCD warmup. Measure ABDC, BCAD, CDBA and DACB in that order with no concurrent requests. Preserve six pairs of process and elapsed timestamps relative to a common run origin and all five integer intervals per request. Start before creation of the precision context and prepared replica. Mark completion of setup, prefill, first prediction and the next 63 predictions. Stop after synchronous session and replica release. Source loading, garbage collection before each request, dense checks, detailed projection hooks and result hashing are outside the timed intervals. Keep ordinary request guards and reader/query counters. Require every warmup and timed decision signature and work count to match its own prior audit.

The primary statistic is the median within-order D/A total process CPU ratio including setup, prefill, both clean commits and release. Also report C/A, D/B, D/C and B/A. Give the individual ratios, median and range for both clocks and every phase. Show prefill and first prediction with and without earlier setup costs, plus total decoding. A ratio above one means the numerator takes longer. Publish every measured order including regressions. Prior timings are excluded. Four paired orders on one shared host cannot establish statistical confidence, performance on accelerators, language quality, or savings on other workloads.
