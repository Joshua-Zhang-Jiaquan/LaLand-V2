# Calibrating the cache and allocating probability across sources

[Design](DESIGN.md) · [Replay](README.md) · [Original panel](../ordinary_backoff/TABLES.md)

F2 at 10B positions, one seed, 240 reused development documents and 61,440 targets. Every path uses the native 4K probabilities including the trained pointer. Widths refer to the extra lookup. Lower NLL is better.

Calibration versus original adaptive 16K shows **lower loss**. The original allocation versus uniform carry shows **an unresolved effect**. The two-control test of additional history is **supported**.

| Nats per target | Overall | English | Chinese | Math | QA |
|---|---:|---:|---:|---:|---:|
| Native 4K | 3.6818718 | 3.9216440 | 4.9315978 | 3.0937054 | 2.7805399 |
| Online 4K | 3.4552384 | 3.7416450 | 4.6875157 | 2.8569585 | 2.5348345 |
| Keyed 4K | 3.4429756 | 3.7345622 | 4.6767690 | 2.8453503 | 2.5152210 |
| Fixed short priors 4K | 3.3723379 | 3.6674859 | 4.5873015 | 2.7821492 | 2.4524149 |
| Original adaptive 4K | 3.3553955 | 3.6524784 | 4.5641187 | 2.7687779 | 2.4362069 |
| Original adaptive 16K | 3.3019450 | 3.5717171 | 4.5185753 | 2.7288906 | 2.3885971 |
| Original exchanged | 3.3581246 | 3.6553210 | 4.5671568 | 2.7717805 | 2.4382402 |
| Calibrated 4K | 3.3241927 | 3.6271573 | 4.5114228 | 2.7472135 | 2.4109771 |
| Calibrated 16K | 3.2663496 | 3.5447482 | 4.4565872 | 2.7095447 | 2.3545183 |
| Calibrated exchanged | 3.3298011 | 3.6332834 | 4.5170581 | 2.7539526 | 2.4149102 |
| Constant 4K | 3.3517293 | 3.6483965 | 4.5533947 | 2.7640369 | 2.4410890 |
| Constant 16K | 3.2995619 | 3.5719577 | 4.5044284 | 2.7276783 | 2.3941831 |
| Constant exchanged | 3.3555705 | 3.6526382 | 4.5570776 | 2.7683577 | 2.4442085 |
| Redistributed 16K | 3.3019631 | 3.5717607 | 4.5186372 | 2.7288181 | 2.3886364 |

## Matched differences

Positive values favor the second policy. Only the standardized simultaneous bands determine the decisions. The other intervals are descriptive.

| Difference | Gain | Standardized 95% | Unscaled 95% | Pointwise 95% | Pairs + / − / = |
|---|---:|---:|---:|---:|---:|
| Original adaptive 16K − Calibrated 16K | +0.0355954 | [+0.0248068, +0.0463840] | [+0.0084882, +0.0627026] | [+0.0272500, +0.0449004] | 105 / 15 / 0 |
| Calibrated 4K − Calibrated 16K | +0.0578431 | [+0.0237018, +0.0919843] | [+0.0307359, +0.0849503] | [+0.0340385, +0.0889951] | 87 / 33 / 0 |
| Calibrated exchanged − Calibrated 16K | +0.0634515 | [+0.0293535, +0.0975494] | [+0.0363443, +0.0905587] | [+0.0397410, +0.0944992] | 96 / 24 / 0 |
| Redistributed 16K − Original adaptive 16K | +0.0000181 | [-0.0001580, +0.0001942] | [-0.0270891, +0.0271253] | [-0.0001281, +0.0001600] | 37 / 34 / 49 |

The standardized critical value is 2.404579. All four differences use the same 10,000 draws of whole reciprocal pairs within domains. A zero scale gives no directional claim.

| Difference | English | Chinese | Math | QA | Bootstrap SD |
|---|---:|---:|---:|---:|---:|
| calibration | +0.0269689 | +0.0619881 | +0.0193458 | +0.0340788 | 0.0044867 |
| history | +0.0824091 | +0.0548356 | +0.0376687 | +0.0564588 | 0.0141984 |
| opening | +0.0885352 | +0.0604710 | +0.0444079 | +0.0603918 | 0.0141804 |
| address | +0.0000436 | +0.0000620 | -0.0000724 | +0.0000393 | 0.0000732 |

## Shared lookup work and support

Each row includes 61,440 four-key queries. Short queries count all three lengths on a miss. Gains against native divide each signed sum by all targets.

| View | Four hits | Short queries | Votes | Supported | Supported gain | Other gain | Worst prefix vs native |
|---|---:|---:|---:|---:|---:|---:|---:|
| local | 14,580 | 140,580 | 230,152 | 24,595 | +0.4639263 | -0.1062473 | 2.2440149 |
| intact | 17,955 | 130,455 | 268,179 | 27,130 | +0.5391228 | -0.1236006 | 2.0985743 |
| exchange | 14,731 | 140,127 | 247,926 | 24,988 | +0.4555371 | -0.1034664 | 2.2588663 |

Gains below compare the original adaptive policy to calibration, dividing each contribution by all targets. The last two columns give the maximum cumulative excess in nats and the largest numerical discrepancy.

| View | Supported | Unsupported | Best pair of fractions | Audit error |
|---|---:|---:|---:|---:|
| local | +0.0851986 | -0.0539958 | 2.7725887 | 4.41e-14 |
| intact | +0.0934036 | -0.0578082 | 2.7725887 | 5e-14 |
| exchange | +0.0784295 | -0.0501060 | 2.7725887 | 5.92e-14 |

The original trajectory inherited address credit at 11,319 targets. Uniform redistribution changed 433 pooled distributions and 213 observed losses at tolerance 10⁻¹². This diagnostic keeps the original update, copy mass and lookup. It isolates assignment of credit at the current step.

Calibration needs eight log weights and no carried addresses. The original uses up to ten scalar weights and four positions. Both still need the lookup tables. Equal posting counts establish neither equal time nor serving speed. Both overlays can increase native probability only on directly supported IDs. This development comparison cannot establish reasoning or generalization.
