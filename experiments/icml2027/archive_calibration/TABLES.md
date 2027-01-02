# Does the calibrated lookup benefit from the opening?

F2 at step 11,778, seed 42. Each path reuses the same 4K neural scores with learned pointer on 40 constructed development histories and 10,240 targets. Loss is in nats per target.

Path | Mean | English | Chinese
---|---:|---:|---:
| native | 4.44887621 | 3.97863437 | 4.91911804 |
| adaptive | 4.09554657 | 3.52250944 | 4.66858370 |
| intact | 4.06726007 | 3.50592256 | 4.62859758 |
| recent | 4.16952907 | 3.70950050 | 4.62955765 |
| exchange | 4.15835940 | 3.70779253 | 4.60892627 |

## Gain over each control

Positive means lower loss for calibrated intact. Adaptive is the prior intact policy. Recent and exchange recompute both exact and fallback gates with fresh weights. The additional-history criterion requires positive lower limits against both. It was **unmet**.

Control | Gain | English | Chinese | Joint 95% band | Direction | Supported / unsupported
---|---:|---:|---:|---:|---|---:
| adaptive | +0.0282865 | +0.0165869 | +0.0399861 | [-0.00865453, +0.0652275] | unresolved | +0.0758988 / -0.0476123 |
| recent | +0.102269 | +0.203578 | +0.000960062 | [-0.109351, +0.313889] | unresolved | +0.110246 / -0.00797731 |
| exchange | +0.0910993 | +0.20187 | -0.0196713 | [-0.122847, +0.305046] | unresolved | +0.113262 / -0.0221631 |

Control | Pair + / − / tie | Removed | Trimmed | Pointwise 95% | Unscaled 95%
---|---:|---:|---:|---:|---:
| adaptive | 12 / 8 / 0 | 3 | -0.000901968 | [-0.00182957, +0.0649916] | [-0.178902, +0.235475] |
| recent | 8 / 12 / 0 | 3 | -0.00368887 | [-0.0046075, +0.310066] | [-0.10492, +0.309458] |
| exchange | 10 / 10 / 0 | 3 | -0.0159182 | [-0.0300546, +0.308669] | [-0.116089, +0.298288] |

The 10,000 paired draws resample ten whole reciprocal pairs per language. Approximate simultaneous bands use a fixed bootstrap SD and common critical value 2.16236. Zero scales remain unresolved. The trimmed mean removes up to three positive pairs with largest gain. Pair signs use tolerance 1e−12. Trimming, pointwise intervals and unscaled bands are descriptive.

## Lookup work and native gain

View | Exact / short active | Short queries | Exact / short votes | Opening / crossing votes | Supported targets | Native gain on supported / unsupported
---|---:|---:|---:|---:|---:|---:
| intact | 1850 / 8208 | 25170 | 3995 / 51298 | 4668 / 0 | 3717 | +0.467744 / -0.0861274 |
| recent | 1467 / 8450 | 26319 | 3248 / 49797 | 0 / 0 | 3404 | +0.361444 / -0.0820965 |
| exchange | 1631 / 8420 | 25827 | 3705 / 52179 | 4102 / 0 | 3541 | +0.376058 / -0.0855413 |

Each calibrated path makes 10,240 exact queries. Vote counts include all returned postings before longest-match filtering. Support uses the selected histogram, intact for the comparisons and each view’s own for native minus calibrated. Both contributions use all targets as denominator.

Recent omits the first 258,048 IDs. Exchange replaces them with the partner’s opening. An opening-dependent posting is at least 265,969 positions back even across the join. Earlier changes can also affect subsequent weights or open local lookups. These paired measurements on reused packed histories cannot establish natural-document transfer, neural context use or serving speed. No selection.

[Design](DESIGN.md) · [Prior](../backoff_state/TABLES.md)

Aggregate SHA-256 `cb3ee225a275df0bdd34c63510c8503d510776598cdd823d7b0637acc35364ff`
