# What changes when a candidate has no local semantic key?

[Frozen exception](MISSING.md) · [Support counts and mass](WORK.md) · [Primary comparisons](PRIMARY.md)

The primary rule uses ½ for the unavailable share. The two extremes modify that feature on exactly the same remainder entries. All three preserve zero semantic mass for words supported only by the older lexical history. Each rule has its own complete family of 12 paired tests.

| Missing share | Reader | Nats per target | Greedy hits | Accuracy | Change in loss vs ½ | Net correct vs ½ |
|---|---|---:|---:|---:|---:|---:|
| 0 | RL | 2.77931637 | 8,106 | 49.475% | +0.00103588 | +0 |
| 0 | AL | 2.84695563 | 7,984 | 48.730% | +0.00103588 | +0 |
| ½ | RL | 2.77828049 | 8,106 | 49.475% | +0.00000000 | +0 |
| ½ | AL | 2.84591975 | 7,984 | 48.730% | +0.00000000 | +0 |
| 1 | RL | 2.77727179 | 8,106 | 49.475% | -0.00100869 | +0 |
| 1 | AL | 2.84491106 | 7,984 | 48.730% | -0.00100869 | +0 |

All other path means and hit counts matched exactly. The simultaneous bounds may move even for an unchanged mean because the maximum over the comparison family is recomputed.

| Check | Zero | Midpoint | One |
|---|---|---|---|
| Older words improve the local reader | No | No | No |
| Local gap to full below 0.05 | No | No | No |
| Archived keys improve over local | Yes | Yes | Yes |
| Aligned archive beats local and rotated | Yes | Yes | Yes |
| Local reader improves on the shared lexical gate | No | No | No |

The five decisions agreed across the three conventions.
The endpoints need not bound intermediate responses. These results do not authorize choosing a preferred convention after seeing performance.

[All comparisons at zero](ZERO.md) · [All at one](ONE.md)

## Verification

The same 64 histories contributed 256 labels each. We replayed 64 original measurements and seven altered suffixes. Changes at seven cutoffs were checked on 13 forecast distributions through the altered position. The maximum absolute prefix differences were 7.11e-15 in log forecasts and 4.16e-15 in losses before each alteration. These checks are confined to the designated sentinel document.

| Missing share | Critical value | Largest discrepancy in independent replay |
|---|---:|---:|
| 0 | 2.66379901 | 1.67e-16 |
| ½ | 2.66457560 | 1.11e-16 |
| 1 | 2.66500088 | 1.67e-16 |

The private check used bootstrap multiplicities to recalculate the mean, standard error, percentile bounds and simultaneous bands. The released summary allows reconciliation of the aggregate tables and checks. It contains no individual predictions or resampling vectors.
