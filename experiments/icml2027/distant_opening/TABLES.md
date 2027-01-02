# Does the distant opening help the frozen F2 reader?

[Source and pairing rules](../tail_scope/DESIGN.md) · [Inference](../distant_effect/README.md)

Step 11,778, seed 42. Each of 20 same-tag reciprocal pairs contributes two recipients and 512 targets. All 10,240 targets count equally. At least 266,241 positions separate the nearest opening token from each target. The 3,840-token neural crop stays fixed.

**The three comparisons do not jointly clear zero.**

## Negative log likelihood

Lower is better. Values are nats per target. The Chinese column represents one pair.

| Channel | All 20 pairs | Math, 19 pairs | Chinese, 1 pair |
|---|---:|---:|---:|
| native | 3.20074417 | 3.08840952 | 5.33510249 |
| recent | 2.92903378 | 2.84400115 | 4.54465372 |
| full | 2.92772558 | 2.84262410 | 4.54465372 |
| exchanged | 2.92913861 | 2.84411149 | 4.54465372 |
| remote | 2.92473960 | 2.83940858 | 4.54602901 |
| swapped | 2.93139476 | 2.84637111 | 4.54684417 |
| fixed | 2.92173532 | 2.83624610 | 4.54603049 |

Recent uses the common history. Full and exchanged pool the two sources. Remote and swapped isolate votes from the intact and donor openings respectively, with adaptive trust over recent. Fixed uses the intact opening with a fixed prior.

## Paired differences

A positive difference favors the method on the right. The first three rows use one simultaneous 95% band. The other rows are descriptive.

| NLL difference | Mean | Simultaneous band | Math | Chinese | Positive / tied / negative | Median | Removed | Trimmed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| recent − remote | +0.00429418022 | [-0.00262410461, +0.0112124651] | +0.00459257322 | -0.00137528676 | 7 / 0 / 13 | -0.00169462241 | 3 | -0.00112606879 |
| swapped − remote | +0.00665516236 | [-0.00026312247, +0.0135734472] | +0.00696253059 | +0.000815166033 | 18 / 0 / 2 | +0.000602854174 | 3 | +0.00117537927 |
| full − remote | +0.00298597999 | [-0.00393230484, +0.00990426482] | +0.00321552034 | -0.00137528676 | 6 / 0 / 14 | -0.0017976726 | 3 | -0.00163874647 |
| recent − full | +0.00130820023 | — | +0.00137705288 | +0 | 8 / 3 / 9 | +0 | 3 | +4.27058098e-05 |
| exchanged − full | +0.00141302779 | — | +0.00148739767 | +0 | 9 / 2 / 9 | +0 | 3 | +0.000152407827 |
| fixed − remote | -0.00300427802 | — | -0.00316247588 | +1.48126816e-06 | 11 / 0 / 9 | +0.000129305595 | 3 | -0.00475391687 |

PCG64 seed 42 generates 10,000 unstratified bootstrap samples of 20 whole pairs. The 95th percentile of the largest absolute centered error is 0.00691828483. Ties use 1e−12 nats. Each trimmed mean excludes up to three of its most favorable pairs. Trimming does not change the decision.

## Intact opening coverage

Each contrast shows its mean on the indicated targets and its contribution to the all-target mean. Contributions add within a partition. The support rows overlap. A miss has an active lookup with no target vote. No direct support also includes inactive lookups.

| Intact selection | Targets | Share | Direct | Target votes | Recent − remote | Contribution | Swapped − remote | Contribution | Full − remote | Contribution |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Length 0 | 1947 | 19.01% | 0 | 0 | +0 | +0 | -0.000792983531 | -0.000150775287 | +0.00012677578 | +2.41047307e-05 |
| Length 1 | 3891 | 38.00% | 578 | 954 | -0.000999909903 | -0.000379946234 | +0.00174696245 | +0.000663811611 | -0.000938604586 | -0.000356651411 |
| Length 2 | 2192 | 21.41% | 537 | 1019 | +0.00733157243 | +0.00156941472 | +0.0105952218 | +0.00226803966 | +0.00669806059 | +0.0014338036 |
| Length 3 | 991 | 9.68% | 295 | 591 | +0.0217245902 | +0.00210244813 | +0.0248586075 | +0.00240575001 | +0.0177704117 | +0.00171977324 |
| Length 4 | 1219 | 11.90% | 651 | 1755 | +0.00841934317 | +0.00100226361 | +0.0123345073 | +0.00146833637 | +0.00138563272 | +0.000164949833 |
| Active | 8293 | 80.99% | 2061 | 4319 | +0.00530235204 | +0.00429418022 | +0.00840381062 | +0.00680593765 | +0.00365725342 | +0.00296187526 |
| Direct | 2061 | 20.13% | 2061 | 4319 | +0.114125548 | +0.0229699956 | +0.113630299 | +0.022870317 | +0.102328708 | +0.0205956511 |
| Missed | 6232 | 60.86% | 0 | 0 | -0.0306868341 | -0.0186758154 | -0.0263958993 | -0.0160643793 | -0.0289746253 | -0.0176337759 |
| No direct support | 8179 | 79.87% | 0 | 0 | -0.0233818743 | -0.0186758154 | -0.0203011595 | -0.0162151546 | -0.0220470758 | -0.0176096712 |

The largest cumulative excess over recent from each recipient’s reset was 0.693147181 nats for remote and 0.693147181 for swapped. Both obey the log(2) cap within 2e−10 nats. This bound applies to prefixes only.

These training-source endings can share content with assigned openings. Math accounts for 19 pairs. The result cannot establish an independent test score, broader language coverage or a longer learned neural window. It changes no admission decision.

Aggregate SHA-256 `51596cde3d9aabcdca4949e932d551add5e92703e76be7152312a27402a967d6`
