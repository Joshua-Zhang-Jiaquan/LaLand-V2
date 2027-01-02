# Dense scores changed with the shape of the request

[Original design](DESIGN.md) · [Aggregate errors](incident.json) · [Diagnostic implementation](geometry.py)

The original clock **failed**. It completed five histories and stopped
on the sixth, before any timing for that history. The one-row dense
reference exceeded the registered absolute limit of 0.000002 relative
to the corresponding row of the 258-row reference. Keep the partial
clocks private and unused. No complete timing comparison or advancement
is possible under that design.

## What differed?

Two independent, untimed runs through all eight histories produced the
same aggregate. Each compared a single query at row index 2 against
12,288 earlier keys per history. The single and batch dense operations
ran on the same FP32 inputs and used the same scaling. Duplicating the
query for a two-row multiply reproduced the selected batch row exactly
on these arrays. This is consistent with a change of BLAS reduction
order with the shape of the request.

| Comparison | Maximum absolute difference | Over 0.000002 out of 98,304 |
|---|---:|---:|
| Single vs corresponding dense batch row | 0.000002145767 | 1 |
| Single vs FP64 reference | 0.000000558053 | 0 |
| Dense batch row vs FP64 reference | 0.000002075545 | 1 |
| Two-row first result vs dense batch row | 0 | 0 |
| FP64 products with FP32 scaling vs FP64 reference | 0.000000117096 | 0 |
| Single vs FP64 products with FP32 scaling | 0.000000551651 | 0 |
| Dense batch row vs FP64 products with FP32 scaling | 0.000001983128 | 0 |

The FP64 reference converts the unscaled inputs, multiplies them and
divides by 640. The other FP64 product converts both inputs after the
usual division by the FP32 square root of 640. The largest absolute
reference score was 3.744467. FP64 serves as a numerical reference.
The Python and compiled M implementations were byte-identical for
each single-query array. This diagnosis does not measure reranking,
prediction quality or the numerical behavior of a GPU.

## A new descriptive clock

Use the same eight histories, queries, earlier keys, library, CPU class,
paths, code, timers, warmups, six orders, repeats, medians and ratios as
in the [original](DESIGN.md). Start from the beginning in a new process.
Leave Q unpadded. No diagnostic operation enters a measured call.
Compare each return byte by byte to a reference of the **same shape**.
Both M implementations share the Python reference. The Q batch must
match the original full computation, including its identity gather.
The single Q operation must be repeatable before and after the clock.

Recompute all numerical comparisons after timing each history. Require
the exact earlier failure, count, maxima and diagnostic aggregate before
releasing any timing. No tolerance is increased. Reject incomplete
rosters and schedules. All 1,296 measured returns must be verified
separately. The eight histories are a reused sample on a shared host.
Report CPU and wall time for the earlier score operation only.
A favorable ratio cannot advance this diagnostic to a larger reader.

Call `geometry.observe` in place of `measure.observe` for each verified
history. Preserve the resulting timings and evidence separately in
registered order. Run `geometry.summarize(times, evidence)` and
`geometry.render` on the complete set. Use the same thread settings and
tests as in the [README](README.md). No clock uses the duplicated query.
