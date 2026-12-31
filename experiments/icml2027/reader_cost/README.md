# Shorter neural prefill with an unchanged long lexical index

[Registered design](DESIGN.md) · [Timings and paired ratios](TABLES.md) · [Recorded observations](trained-8954.json) · [Separate accuracy check](../trade_figure/README.md)

On one CPU thread, shortening F2's neural prefix and using one query
reduced median prefill from **2.298 to 0.590 seconds**. Median time
through the first prediction fell from 2.585 to 0.870 seconds. Across
a complete request with 64 forced decisions, the original configuration
used **1.081 times** the process CPU time of the reduced one, taking
the median of four paired ratios. Later decoding dominated both totals.

| Configuration | Neural prefix | Queries per block | CPU prefill | CPU first 64 predictions including prefill |
|---|---:|---:|---:|---:|
| A | 16,128 | 1 | 0.590 s | 17.369 s |
| B | 16,128 | 2 | 0.589 s | 17.319 s |
| C | 65,280 | 1 | 2.261 s | 18.656 s |
| D | 65,280 | 2 | 2.298 s | 18.778 s |

Keeping two queries and changing only the neural prefix gave a median
paired ratio D/B of 1.093. Changing only query count at a fixed width
gave B/A of 0.999 and D/C of 1.008. Both query-only ranges crossed 1.
There is no clear time advantage here from removing just the second
query. The length comparison is more promising, particularly for prefill.

## Measurement limits

The paired D/A CPU ratios ranged from 1.054 to 1.152. Elapsed time on
the shared machine was noisier. Its ratios ranged from 0.966 to 1.445.
These are repeat ranges on a fixed input, with no claim of statistical
independence. They cannot predict H100 latency or training speed.

All four configurations use the same step 8,954 trained F2 and a
65,536-position Python index populated from all 65,280 prefix IDs.
A generated distant motif keeps lookup active at every prediction.
Each decision includes an actual greedy search and a full vocabulary
normalization. The accepted ID is teacher-forced for matched work. The
two blocks made exactly two query calls in A and C, four in B and D.
The neural-only prefill made none. No inference from future labels,
weight change, hardware optimization or change to training took place.

This is an uncached CPU reference for model arithmetic. The BF16
autocast parameter cache was disabled. First measure the cost of
repeated conversions and the vocabulary path before deciding which
decoder operations to optimize. A production comparison also needs
accelerator timing, natural hits and misses, and free generation.

## Verification

From `experiments/icml2027`, the first command reproduces every time
summary from the recorded integer clocks and independently checks the
paired ratios with rational arithmetic. The second runs generated
fixtures. The final command requires the private training checkpoint
and produces a new timing sample. Compare decision digests and query
counts across machines. Do not expect identical clock readings.

```sh
python -BS -m reader_cost.verify | cmp - reader_cost/TABLES.md
python -B -m unittest discover -s reader_cost/tests
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m historical_reader reader_cost --root "$ROUND_FOUR" > "$NEW_TIMING"
```
