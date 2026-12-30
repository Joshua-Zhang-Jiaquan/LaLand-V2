# Does removing duplicate memory help?

**Under the same historical search, S08 achieved the lowest 16K text loss.** Keeping a promoted page in the background as well as the exact bank increased loss by 0.0799 nats per token. S20 scored better on text with a more recent search range, but its search cannot reach any of the single-key target regions. None of the four models recovered a complete linked answer.

[Paired development records](paired.json) · [Screen table](README.md) · [Gate and weighting study](MEMORY-GATES.md) · [Numerical stress tests](../qualification/MEMORY.md)

## Four memory configurations

All models had 199,690,785 parameters. They used the same data order, 512 updates, 268,435,456 positions, seed 42, hierarchical stack, masked decoder, additive memory, count adjustment, pointer and evidence loss. The registered architectural difference is the [correction setting](../../../experiments/icml2027/architecture/memory.py). It changes the actual retrieval range for S20. None of these four runs uses decay.

| Model | Treatment of exact reads | 16K loss | 4K minus 16K | Linked loss | Positions/s |
|---|---|---:|---:|---:|---:|
| [S08](s08-pointer-s42.json) | Omit the latest page from the prefix sum, then subtract selected historical writes | 7.4289 | −0.0763 | 6.8914 | 416,769 |
| [S18](s18-subtraction-s42.json) | Subtract all exact pages from the full sum in one contraction | 7.4553 | −0.0993 | 6.8641 | 420,160 |
| [S19](s19-uncorrected-s42.json) | Keep all writes and the full token count in the background | 7.5089 | −0.0773 | 6.9272 | 420,602 |
| [S20](s20-resident-s42.json) | Accumulate evictions and add the unselected resident writes | 7.1924 | −0.0017 | 6.8448 | 405,890 |

S08 and S18 are algebraically equivalent for this additive memory in exact arithmetic. Floating-point operation order differs. The loss difference is between two trained models. It does not identify a numerical cause. At update two the subtraction audit sampled 4,177,920 coordinates per model on S08 and S18. Each had zero flags and zero nonfinite or nonpositive values. S19 and S20 have no such subtraction to audit. These measurements cannot certify stability at later updates or longer lengths.

## Paired differences relative to S08

A negative loss difference favors the listed model. A positive change in the 4K minus 16K comparison means it benefited more, or was hurt less, by additional context. Intervals are pointwise 95% paired document bootstrap intervals. They describe the development examples at one seed.

| Comparison | Change in 16K loss | Change in 4K minus 16K | Change in linked loss |
|---|---:|---:|---:|
| S18 minus S08 | +0.0264 [+0.0053, +0.0479] | −0.0230 [−0.0528, +0.0044] | −0.0273 [−0.0786, +0.0208] |
| S19 minus S08 | +0.0799 [+0.0523, +0.1108] | −0.0010 [−0.0319, +0.0272] | +0.0358 [−0.0155, +0.0861] |
| S20 minus S08 | −0.2366 [−0.2834, −0.1932] | +0.0746 [+0.0476, +0.1024] | −0.0467 [−0.1059, +0.0086] |

S20 also improved 4K loss by 0.1619 nats per token. Its own 16K score remained slightly worse than its 4K score. The [resident page restriction](../../../experiments/icml2027/region_bound/README.md) leaves only regions 125–127 available, while the latest target is in region 118. S20 cannot meet the 14-of-20 region requirement in this configuration. The contrast combines an eviction queue, exclusion without subtraction and a narrower historical search. It cannot isolate a benefit from eviction alone. S08, S18 and S19 offered broader search, but all four had zero net single-key recoveries in both languages.
