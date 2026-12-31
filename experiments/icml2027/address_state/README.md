# One observed readout did not predict the next address choice reliably

**Stop this policy.** On F2 at 8,834 updates, the scalar state changed 251 of the 713 weak remote choices, affecting 113 of 236 documents. The cued selector minus state-policy loss was −0.00039 nats per target [−0.00386, +0.00368]. Fifty-eight documents improved and 55 worsened. Both were identical on the remaining 123. The previous-score control and 4K crop were also indistinguishable from the state policy. There will be no tuning of this rule on this panel.

[Specification](DESIGN.md) · [Aggregate and intervals](replay.json) · [Prefix-only state](policy.py) · [Analysis](analysis.py)

## What is available with two predictions?

| Reader | Cued minus single policy | Cued minus two-address mixture | Short minus two-context mixture |
|---|---:|---:|---:|
| F2 at 8,834 | −0.00039 [−0.00386, +0.00368] | +0.00815 [+0.00380, +0.01410] | +0.00616 [+0.00356, +0.00940] |
| F1 at 8,834 | −0.00102 [−0.00438, +0.00304] | +0.00765 [+0.00322, +0.01357] | +0.00689 [+0.00395, +0.01042] |
| F2 at 2,048 | −0.00154 [−0.00692, +0.00504] | +0.01524 [+0.00830, +0.02412] | +0.01364 [+0.00784, +0.02105] |

All entries use 60,416 matched teacher-forced targets. Positive differences favor the second method. Intervals are percentiles of 10,000 paired whole-document draws at seed 42 with 59 documents per domain. The development panel and training seed are shared. These are exploratory comparisons.

At the late F2 checkpoint, native loss was 4.01000, cued 4.00242 and the short crop 4.00418. The mixture of native and cued readers scored 3.99427. It improved average loss over cued, but 79 documents improved and 127 worsened. A small number of large gains can dominate. Choosing one pair based on both experts' previous cumulative losses yielded only +0.00092 [−0.00356, +0.00678] over cued. The posterior mixture of cropped and cued experts scored 3.99802. These are sequence likelihoods evaluated from both experts' archived outputs. They require access to both predictions and provide no low-compute speed claim.

## Verification

Each expert sees the same realized tokens. Its prior weight is one half. Its posterior updates after every token. Summing log probability over the entire suffix yields the log of the equal mixture of complete path probabilities. The first position of each block uses the two prefix likelihoods through the preceding block. The tests match the explicit token loop, check the log(2) regret bound and make rejected observations unavailable to the single-readout policy.

The archive contains the original `bothgates-F2-8834`, `bothgates-F1-8834` and `bothgates-F2-2048` directories. A replay first verifies their original headers and receipts, the public digests, all matched cue decisions and both previously published baseline aggregates. Two complete runs agreed byte for byte.

```bash
python -B -m address_state.analysis --archive "$PRIVATE" | cmp - address_state/replay.json
```
