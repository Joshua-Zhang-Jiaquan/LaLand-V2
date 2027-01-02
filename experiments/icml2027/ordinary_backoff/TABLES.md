# How much context does the sparse reader need?

[Decision rule](DESIGN.md) · [Method](README.md) · [Aggregate](result.json)

F2 at 10B positions, seed 42. The 240 ordinary documents exclude the 16 sources in the earlier comparison. There are 60 per domain and 61,440 scored targets. Each sparse policy uses the same 4K neural likelihoods. Only the index gets more text. Native 16K extends neural input and has no extra continuation index.

| Supported under the simultaneous intervals | Result |
|---|---|
| Shorter keys improve the 4K policy | yes |
| Additional index history helps against both controls | unresolved |
| Sparse 16K scores below native 16K | yes |
| All criteria | unresolved |

## Conditional language loss

Values are nats per target. Lower is better.

| Policy | Overall | English | Chinese | Math | QA |
|---|---:|---:|---:|---:|---:|
| Native 4K | 3.681872 | 3.921644 | 4.931598 | 3.093705 | 2.780540 |
| Online 4K | 3.455238 | 3.741645 | 4.687516 | 2.856958 | 2.534834 |
| Keyed 4K | 3.442976 | 3.734562 | 4.676769 | 2.845350 | 2.515221 |
| Fixed 4K | 3.372338 | 3.667486 | 4.587302 | 2.782149 | 2.452415 |
| Adaptive 4K | 3.355395 | 3.652478 | 4.564119 | 2.768778 | 2.436207 |
| Adaptive 16K | 3.301945 | 3.571717 | 4.518575 | 2.728891 | 2.388597 |
| Exchanged 16K | 3.358125 | 3.655321 | 4.567157 | 2.771780 | 2.438240 |
| Native 16K | 3.681252 | 3.907434 | 4.944047 | 3.095202 | 2.778324 |

## Paired comparisons

Positive differences favor the policy on the right. The last column removes up to three largest positive pairs as a sensitivity check. Primary estimates include all pairs.

| Difference | Mean | Paired 95% | Simultaneous 95% | Pairs + / − / = | After trim |
|---|---:|---:|---:|---:|---:|
| Keyed 4K − Adaptive 4K | +0.087580 | [+0.077495, +0.098298] | [+0.020687, +0.154474] | 120 / 0 / 0 | +0.081855 (3) |
| Adaptive 4K − Adaptive 16K | +0.053450 | [+0.030583, +0.083658] | [-0.013443, +0.120344] | 87 / 33 / 0 | +0.033858 (3) |
| Exchanged 16K − Adaptive 16K | +0.056180 | [+0.033241, +0.086308] | [-0.010714, +0.123073] | 94 / 26 / 0 | +0.036586 (3) |
| Native 16K − Adaptive 16K | +0.379307 | [+0.315675, +0.450154] | [+0.312413, +0.446200] | 119 / 1 / 0 | +0.344219 (3) |

## Block position and domain

First positions cover 1,920 targets. Later positions cover 59,520. Only a mean is available for each native 16K suffix.

| Difference | First | Later | English | Chinese | Math | QA |
|---|---:|---:|---:|---:|---:|---:|
| Keyed 4K − Adaptive 4K | +0.087380 | +0.087587 | +0.082084 | +0.112650 | +0.076572 | +0.079014 |
| Adaptive 4K − Adaptive 16K | +0.047575 | +0.053640 | +0.080761 | +0.045543 | +0.039887 | +0.047610 |
| Exchanged 16K − Adaptive 16K | +0.049216 | +0.056404 | +0.083604 | +0.048582 | +0.042890 | +0.049643 |
| Native 16K − Adaptive 16K | — | — | +0.335717 | +0.425472 | +0.366311 | +0.389726 |

## Index coverage

Short queries run only after a four-ID miss. The covered column counts accepted tokens among those votes, before weighting.

| View | Four-ID hit | Any shorter key | Covered |
|---|---:|---:|---:|
| local | 14,580 | 37,754 | 14,177 |
| intact | 17,955 | 38,418 | 14,709 |
| exchange | 14,731 | 39,665 | 14,522 |

The analysis resamples 30 reciprocal pairs per domain 10,000 times. The common radius is 0.066893 nats. The largest absolute discrepancy from the likelihood oracles is 1.69e-14 nats. The largest cumulative loss increase for the adaptive step from reset is 0.421655 nats, bounded by log(2).

These are repeated development measurements. The intervention can change how coherent the opening is. It cannot identify neural use of distant information or establish generic language improvement, serving cost or usefulness at 524K.
