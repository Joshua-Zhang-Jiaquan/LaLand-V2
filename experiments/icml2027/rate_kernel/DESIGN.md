# What does it cost to read the M archive on one CPU thread?

This is a timing study of a single operation. First require all five
[quality criteria](../rate_archive/DESIGN.md) on the original 64 histories.
The full-precision reader and the fitted M archive must be pinned. If M
fails, leave the development timing unopened.

## Controls

Time a request for earlier dot products only, including all query work.
A request takes an existing archive and either a single
query or the batch of 258 query rows used for 256 predictions.

| Path | Already resident | Timed |
|---|---|---|
| Q | Scaled full 640-dimensional FP32 keys | Scale current FP32 queries by 1/sqrt(640), then multiply by the transposed earlier array |
| Python | Same M codes, static book | Original `rate_archive.codec.scores` |
| Compiled | Same M codes, static book | Same query projection and table generation, with compiled gather and add |

Q starts after converting BF16 to FP32 and applying the usual
`1/sqrt(640)` scaling to earlier keys. Since every Q selector points to
itself, do not charge Q a gather for that permutation. This is a strong
warm comparator. Do not ascribe its expanded resident size to all dense
readers. Python and Compiled regenerate the lookup tables on each request.
They receive no predecoded vectors or preprojected queries. Include input
validation, call overhead, copies within the operation and a new FP32
output. No arm includes index construction, writes, the one-time compiler
invocation, archive transfer, neural forward, lexical search, local
scores, reranking or decoding. Do not infer serving latency, memory
traffic, energy, cost per correct answer or a GPU advantage.

Require byte identity between the two M results, including signed zeros,
on both geometries. Verify the full Q batch against the original Q
calculation, including a gather. A one-query BLAS kernel may change the
last bits relative to a matrix multiply. Bound its discrepancy from the
corresponding batch row by 0.000002. Do not rerank the outputs.

## Paired schedule

Use the first and last history per domain in the registered interleaved
roster. Use row 2 of the 258-row query batch for the single-query
measurement. Include the two auxiliary rows in the full batch.
Build untimed Q and Python reference arrays. Run one additional warmup
per implementation and shape on each history. Rotate
the six possible orders of the three implementations by history index
and shape. Execute all six orders once per history and shape. Each
implementation therefore runs first, second and third equally often.
Within each measured call, repeat the single query eight times or the
batch once. Retain per-call timing, excluding comparison and digest work.
Verify each measured return outside the timed region.

Record process CPU and wall nanoseconds separately in a single-threaded
process. Disable cyclic garbage collection for each three-way comparison,
then restore its original setting. Record compiler version, flags,
numerical library and CPU class without machine identifiers. Require
consistent outputs across repetitions. Record no case-level data in
the public report.

For each history and shape, divide each elapsed time by the repeat
count and take the median per implementation. Compare the median
across histories of the **paired ratios** of those times. Also report
the medians of the times, the minimum and maximum ratios, and strict
win counts. Report the two shapes separately. Require a median CPU
ratio below one against Python and at most 1.30 against Q, in both
shapes, to justify timing a larger reader. Report wall time without
using it for a decision on this shared host. The eight histories are
a cost sample. No confidence or population claim follows.
