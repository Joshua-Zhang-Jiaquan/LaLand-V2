# A longer sparse cache helped on continuous training histories

**Training diagnostic only.** At update 8,954, extending the exact continuation cache from 16K to 65K with the same native 16K F2 neural reader reduced teacher-forced NLL by **0.06138 nats per target** [0.01344, 0.12342]. Substituting an unrelated older history in the cache cost **0.06305 nats** [0.01498, 0.12511]. Both criteria passed. The cache gained a similar amount on F1. Evidence for a superior learned loop is still missing.

[Registration](DESIGN.md) · [Complete report](f2-f1-8954.json) · [Original cohort](../source_65/DESIGN.md) · [Packed development comparison](../suffix_cache/README.md)

[The late checkpoint and paired changes](../suffix_trajectory/README.md) now cover the same 110 histories at update 10,882.

## What changed?

A frozen neural reader supplied P on the same 28,160 targets. An external token index looked up the last four visible IDs, reranked up to four occurrences by exact agreement through sixteen IDs and pooled tied successors. The posterior weighted P against a fixed equal blend of P and the sparse distribution whenever a match existed. The comparison changes only the index horizon. The donor control exchanges the older 49,152 positions within domain, preserves the most recent 16,384 and leaves neural likelihoods untouched. A given neural input therefore stays intact even under a donor cache.

| Neural reader | Base loss | 4K cache | 16K cache | 65K cache |
|---|---:|---:|---:|---:|
| F2, native 16K | 3.63353 | 3.45310 | 3.34018 | 3.27880 |
| F1, native 16K | 3.64834 | 3.46491 | 3.35147 | 3.28901 |
| F2, cued 65K | 3.63046 | 3.45147 | 3.33044 | 3.27693 |
| F1, cued 65K | 3.64496 | 3.46294 | 3.34142 | 3.28592 |

| Neural reader | 16K minus 65K cache | Donated minus intact | Fixed Q minus posterior at 65K |
|---|---:|---:|---:|
| F2, native 16K | +0.06138 [0.01344, 0.12342] | +0.06305 [0.01498, 0.12511] | +0.00281 [−0.00010, +0.00612] |
| F1, native 16K | +0.06246 [0.01351, 0.12577] | +0.06405 [0.01512, 0.12747] | +0.00308 [−0.00003, +0.00664] |
| F2, cued 65K | +0.05351 [0.01296, 0.10493] | +0.05520 [0.01457, 0.10671] | +0.00283 [−0.00012, +0.00620] |
| F1, cued 65K | +0.05551 [0.01301, 0.11005] | +0.05712 [0.01451, 0.11162] | +0.00313 [−0.00004, +0.00674] |

The primary F2 length gain minus F1's was −0.00108 nats [−0.00445, +0.00117]. With F2, the fixed Q control already gained 0.05922 nats [0.01062, 0.12122] from the extra history. The posterior gained an additional 0.00216 [0.00069, 0.00387] over that length effect. Its direct advantage over fixed Q at 65K remained uncertain, so the combined criterion for sequential weighting failed.

## Concentration and limits

- On F2 with the 16K base, 36 of 55 reciprocal pairs improved, 18 worsened and one tied. Median improvement was 0.00684 nats. Dropping any pair left +0.03963 to +0.06282. Dropping a domain left +0.03994 to +0.08569.
- The mean gains were +0.11364 in English, +0.18651 in Chinese, +0.00211 in math and +0.01364 in QA. We retained 16, seven, 16 and 16 pairs respectively, using 10,000 whole-pair bootstrap draws stratified by domain. Means use their actual sample weights. These are descriptive intervals, conditional on these rows and one training seed.
- The longer history changed successor distributions at 1,912 positions. For 1,397 targets at least one winning successor outside the shorter crop matched the target. For 1,394, a correct winner lay more than 16,384 positions back. Correct older postings contributed +0.07692 nats averaged over every target. The rest contributed −0.01554. The answer is used solely to annotate these groups after prediction.
- These 110 training members are scheduled from step 10,883 onward. The checkpoint predates those packets. Each input is continuous within a source record, which may itself contain repetitions or concatenations. The earlier [packed comparison](../suffix_cache/README.md) involved different examples and a different base. The comparison between populations does not identify an effect of packing. No model selection, sealed evaluation or proof of long-range reasoning follows.

## Independent verification

The [independent replay](../suffix_history_verify/README.md) recovered all 384 estimates, intervals, domain means and coverage counts. The F2 width comparison with native 16K neural scores favored the 65K cache in 36 document pairs, favored 16K in 18 and tied once. At 65K the sequential rule beat fixed Q in only 14 of 55 pairs. Its small positive mean difference depends on the sizes of the gains and losses. Keep fixed Q as a baseline.

[Figure, data and caption](../cache_history_figure/README.md)

![Effects of 65K history and weight adaptation](../cache_history_figure/history.svg)

## Reproduction

The analysis uses archived FP32 neural losses and computes the sparse mixture in FP64. All 440 indexed histories and 1,760 score trajectories matched independent prefix scans, with maximum absolute score error below 5.4 × 10⁻¹⁵ nats. The report reproduced byte for byte on the integrated source with the original [reader snapshot](../historical_reader/README.md).

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m historical_reader suffix_history.run --root "$ROUND" --pilot "$PILOT" \
 --step 8954 --folder "$SOURCE_ARCHIVE" --report source_65/evidence/step-8954.json \
 --expected 579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073 \
 --profile window_gain/evidence/windows-8954.json \
 --profile-pin 265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98 \
 | cmp - suffix_history/f2-f1-8954.json
```
