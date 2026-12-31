# Exact continuation lookup transfers to four domains

Both readers improved with the same prefix-only cache. On F2 the loss reduction was **0.40283 nats per target** [0.32140, 0.49443] against the neural cue policy and **0.39211** [0.31031, 0.48321] against the prior two-pointer equal blend. The cache helped 191 of 236 F2 documents. Most of the gain can be recovered with a simple fixed copy weight.

[Protocol](DESIGN.md) · [All 49 estimates](paired-8834.json) · [Independent verification](../suffix_verify/README.md) · [Verbatim-span audit](../suffix_repeats/README.md)

![Continuation gains on the separate 16K and packed 65K development panels](../cache_figure/cache.svg)

[Figure and underlying values](../cache_figure/README.md)

## Methods

The 16K reader was frozen at step 8,834, seed 42. A shared panel contains 59 documents per domain. Both readers score all 60,416 labels. The [causal index](../suffix_cache/DESIGN.md) can retrieve continuations matching up to sixteen visible IDs. At every position the lookup precedes the clean ID update. The base cue reader P includes its normal neural pointer. Q assigns half the probability to the next-ID cache when active and otherwise returns P. The posterior starts each aligned 256-token episode with equal odds for P and Q and updates after each observed ID. The static mixture always averages P and Q.

| Loss in nats per target | F2 | F1 |
|---|---:|---:|
| P, neural cue rule | 4.00246 | 4.00976 |
| Two-pointer equal blend | 3.99174 | 3.99883 |
| Q, fixed 16K cache | 3.60059 | 3.60693 |
| Static mixture, 16K cache | 3.63748 | 3.64380 |
| Posterior, 4K cache | 3.67435 | 3.68171 |
| Posterior, 16K cache | 3.59963 | 3.60598 |

## Paired contrasts

Each earlier score minus the indicated posterior score uses identical observations. Positive differences favor the posterior. Intervals are percentile limits of 10,000 paired draws of whole documents within domain at seed 42. The 4K and 16K cache comparison keeps **both neural inputs at 16K**.

| Reduction in NLL | F2 | F1 |
|---|---:|---:|
| P minus 16K posterior | +0.40283 [0.32140, 0.49443] | +0.40378 [0.32235, 0.49470] |
| Two-pointer blend minus 16K posterior | +0.39211 [0.31031, 0.48321] | +0.39285 [0.31142, 0.48346] |
| 4K minus 16K posterior | +0.07473 [0.04984, 0.10334] | +0.07573 [0.05067, 0.10479] |
| Static minus 16K posterior | +0.03785 [0.02800, 0.04859] | +0.03781 [0.02803, 0.04842] |
| Fixed Q minus 16K posterior | +0.00097 [−0.00072, 0.00342] | +0.00094 [−0.00088, 0.00374] |

A 16K cache helped F2 against P by 0.31807 in English, 0.60608 in Chinese, 0.39707 in math and 0.29012 in QA. The gain at the first position of a 32-token block was 0.14402. The remaining 31 positions averaged 0.41118. Their queries can exploit the newer observed labels inside the block.

With a 16K cache, F1 minus F2 was +0.00636 [−0.00131, +0.01392]. F2's extra gain over F1 was −0.00094 [−0.00426, +0.00231]. Neither comparison establishes an F2-specific advantage. The sequential posterior beats the weaker quarter-copy blend but its advantage over fixed Q is unresolved. This result does not establish a benefit from a learned state loop.

## Mechanism and limitations

The 16K index was active at 18,219 targets and returned at least one correct continuation at 12,921. Those correct positions contributed +0.45163 nats to the mean F2 gain and the rest contributed −0.04880. These are outcome-conditioned contributions with a common denominator. We separately [measured repeated spans](../suffix_repeats/README.md) and retained all cases in the main comparison. The evidence supports access to matching text, including at some larger offsets. It leaves reasoning over unseen answers, generation quality and long-document generalization open. A different [65K experiment](../suffix_cache/README.md) missed its prespecified longer-cache criterion.

The F1 and F2 histories and labels agree. Across 944 independent scans, the largest absolute score difference was below 5.4 × 10⁻¹⁵ nats and the largest episode identity error was below 4.6 × 10⁻¹³. A separate implementation rebuilt the postings, integrated the expert probabilities and verified all 49 estimates and decisions. These checks rely on archived neural likelihoods.

## Reproduce

Supply the authenticated [two-pointer archive](../pointer_posterior/README.md) and its prior receipts in the original study layout. The [historical reader](../historical_reader/README.md) restores the scoring source. Run from the experiment directory.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
args=(--root "$ROUND" --pilot "$PILOT" --archive "$ARCHIVE")
python -B -m historical_reader suffix_transfer.run "${args[@]}" | cmp - suffix_transfer/paired-8834.json
python -B -m historical_reader suffix_verify "${args[@]}" --report suffix_transfer/paired-8834.json
```
