# A sparse continuation cache improves copying on packed development text

The [registered primary test](DESIGN.md) **failed**. At a fixed 16K neural context, extending the token cache from 16K to 65K gained 0.00287 nats per target. The paired 95% interval was [−0.00289, +0.01157]. Five pairs improved, twelve worsened and three tied. An exact paired sign-flip sensitivity gave 0.595. Exchanging the older cache history also left the direction uncertain.

There is a separate, much larger gain from **adding exact continuations at all**. The 4K cache already supplies 95.3% of the mean 65K gain against the same neural base. Neither the distance comparison nor the sequential update criterion passed. We retained the frozen rule for a [four-domain check](../suffix_transfer/README.md) and made no changes to the active training jobs.

[All estimates, activity and controls](f2-8954.json) · [Direct scan oracle](oracle.py) · [Bounded implementation](index.py)

## What the cache reads

For each next ID, search the four latest previous occurrences of the visible four-ID suffix with a known successor. Rank by contiguous agreement through sixteen IDs. Use all longest ties, counting duplicate successors. No match leaves the neural prediction P unchanged. On a match the fixed prediction Q is half P and half a normalized distribution over these successors. The static control is the equal blend of P and Q, hence a quarter weight on copying when active. The posterior begins each aligned 256-ID block at equal odds, updated only after each scored ID. Both experts share one neural distribution.

The online product over an episode is the arithmetic mean of the two expert products. Its cumulative excess log loss over the better one is bounded by log(2) for that episode. There is no guarantee it improves either individual token or average prediction. A numerical stress test initially failed because it subtracted large log odds. Centering on the larger log weight before normalization passed that test before the real evaluation.

## Matched results

Forty previously used packed English and Chinese sequences provide 10,240 labels from the F2 checkpoint at step 8,954. Each column fixes a neural reader throughout. Its cue-based vocabulary and pointer prediction is archived in FP64. A 65K cache sees up to 65,535 preceding IDs. The 16K control receives only the matched final 16,384 IDs including the 256 targets. The donor swap changes only the first 49,152 cache positions, leaving both neural predictions intact.

| NLL in nats per target | 16K neural input | 65K neural input |
|---|---:|---:|
| Neural base P | 4.90809 | 4.91094 |
| Posterior with 4K cache | 4.75567 | 4.75844 |
| Posterior with 16K cache | 4.75103 | 4.75397 |
| Posterior with 65K cache | 4.74816 | 4.75127 |
| Fixed Q with 65K cache | 4.74996 | 4.75309 |
| Static blend with 65K cache | 4.75951 | 4.76262 |

| Paired difference, positive favors the latter | 16K neural input | 65K neural input |
|---|---:|---:|
| Base minus 65K posterior | +0.15994 [+0.06938, +0.27062] | +0.15967 [+0.06919, +0.27026] |
| 16K minus 65K posterior | +0.00287 [−0.00289, +0.01157] | +0.00270 [−0.00293, +0.01124] |
| Donated minus intact 65K posterior | +0.00229 [−0.00700, +0.01290] | +0.00214 [−0.00703, +0.01264] |
| Static minus posterior at 65K | +0.01135 [+0.00050, +0.02495] | +0.01134 [+0.00047, +0.02496] |

Intervals resample 20 reciprocal pairs within language, 10,000 times at seed 42. The posterior's increment over fixed Q is only 0.00180 on the 16K reader. Static assigns a smaller copy weight than Q. Its contrast cannot isolate the value of updating odds over a well-calibrated fixed baseline.

## Where older postings helped

The 65K cache returned 2,624 candidates and retained 2,191 ties or single winners over 1,219 active targets. It assigned positive sparse probability to the correct ID 740 times. The mean longest match among active targets was 6.40 IDs. The selected successors had a mean age of 7,417.5 positions, including 340 older than 16,384. Extending 16K to 65K changed the sparse distribution at 195 targets, or 1.90%.

For 90 targets an accepted successor outside the original 16K crop matched the truth. These positions contributed +0.00764 nats averaged over all targets to the primary length effect. All others contributed −0.00476. Older correct postings can tie with local ones. These groups depend on the observed answer and cannot serve as routing rules. The panel contains [no continuous 65K member](../member_tail/README.md).

## Verification and limits

All 160 cache histories and 320 score trajectories matched independent direct prefix scans, with a maximum score difference below 3.6 × 10⁻¹⁵ nats. The cumulative identity error stayed below 4.6 × 10⁻¹³. Sixteen additional future mutations preserved earlier predictions. Both runs reproduced the same report. This offline calculation reuses neural predictions. It cannot establish generation quality, GPU throughput or performance on a sealed benchmark.

The index uses expected constant work per lookup and append at fixed match and candidate limits. Storage grows with history up to the configured cap. Use the [isolated historical reader](../historical_reader/README.md) from the experiment root with the original private development receipts.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s suffix_cache/tests
python -B -m historical_reader suffix_cache.run --root "$ROUND" --pilot "$PILOT" \
  --archive "$DONOR" --short "$CROP" --long "$LONG" | cmp - suffix_cache/f2-8954.json
```
