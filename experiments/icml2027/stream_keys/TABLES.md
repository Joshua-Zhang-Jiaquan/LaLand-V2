# Starting local search at the continuation

Each reader scores the last 256 supplied tokens in 64 familiar 16K histories. Loss is in nats per target. GL uses global lexical search. GS, GF and GR also start with 3,840 local prompt keys. S0, F0 and R0 begin with an empty local index and exactly match GL on the first token. Local counts and lexical evidence also reset. C is the prior calibrated copy comparison.

S uses one search. F adds another probe with the original address. R adds a probe with a revised address. The scoring heads differ across these policies. The comparisons cannot isolate the causal effect of revising an address or establish a speedup.

## Development decisions

R0 is primary. Decisions use unrounded simultaneous lower limits. A dagger marks a constant loss contrast, which cannot pass a loss criterion. The revision check is separate.

| Check | Rows | Requirement | Met |
| --- | ---: | ---: | ---: |
| Gain over GL | 1 | Mean ≥ 0.010 and lower > 0 | No |
| Retention versus GR | 2 | Lower > −0.020 | No |
| Gain over C | 3 | Mean ≥ 0.010 and lower > 0 | No |
| Greedy hits | 1 | R0 at least GL | Yes |
| R0 | 1–3 | All four preceding checks | No |
| R0 versus F0 | 9 | Mean ≥ 0.002 and lower > 0 | No |

## Scores and greedy hits

The pooled score covers 16,384 predictions. Each domain column gives mean loss and correct predictions out of 4,096.

| Path | Loss | Correct | Accuracy | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GL | 3.004065 | 7,522 | 45.911% | 3.435299 · 1,662 | 3.665660 · 1,726 | 2.624874 · 2,040 | 2.290427 · 2,094 |
| GS | 2.974253 | 7,597 | 46.368% | 3.422608 · 1,662 | 3.611928 · 1,740 | 2.596394 · 2,063 | 2.266081 · 2,132 |
| GF | 2.971380 | 7,564 | 46.167% | 3.422523 · 1,651 | 3.605200 · 1,732 | 2.589498 · 2,059 | 2.268298 · 2,122 |
| GR | 2.969543 | 7,556 | 46.118% | 3.420024 · 1,639 | 3.603479 · 1,740 | 2.589890 · 2,055 | 2.264779 · 2,122 |
| S0 | 3.001682 | 7,539 | 46.014% | 3.434629 · 1,668 | 3.660754 · 1,718 | 2.622187 · 2,049 | 2.289160 · 2,104 |
| F0 | 3.001298 | 7,520 | 45.898% | 3.437132 · 1,663 | 3.654152 · 1,705 | 2.621212 · 2,048 | 2.292696 · 2,104 |
| R0 | 3.002074 | 7,522 | 45.911% | 3.436717 · 1,666 | 3.658022 · 1,709 | 2.621040 · 2,048 | 2.292517 · 2,099 |
| C | 3.034984 | 7,540 | 46.021% | 3.440613 · 1,665 | 3.643123 · 1,799 | 2.665189 · 2,021 | 2.391012 · 2,055 |

## Paired loss contrasts

Positive differences favor the right reader. W/T/L counts histories by the sign of each difference. Fixed / lost counts changes in greedy correctness.

Rows 10 and 11 average over 32 and 224 targets per history. Rows 12 and 13 give contributions from 946 far repeats and 1,240 first occurrences, each divided by all 16,384 targets. A far repeat last occurred more than 4,096 tokens earlier. A first occurrence has no match in the full accepted prefix. Both groups are assigned after prediction.

All 13 effects share 20,000 paired whole-history draws within domains (PCG64 seed 177313). Pointwise limits use percentiles. Joint limits use the 95th percentile of the maximum absolute standardized deviation, 2.7800631. Intervals describe this reused development panel.

| Row | Contrast | Gain | Pointwise 95% | Joint 95% | W/T/L | Fixed / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GL − R0 | +0.001991 | [-0.006090, +0.008854] | [-0.008537, +0.012519] | 35 / 0 / 29 | 212 / 212 |
| 2 | GR − R0 | -0.032531 | [-0.043256, -0.022101] | [-0.047682, -0.017379] | 15 / 0 / 49 | 313 / 347 |
| 3 | C − R0 | +0.032910 | [+0.003408, +0.060048] | [-0.007398, +0.073219] | 44 / 0 / 20 | 763 / 781 |
| 4 | GL − S0 | +0.002383 | [-0.004725, +0.008770] | [-0.007196, +0.011961] | 34 / 0 / 30 | 188 / 171 |
| 5 | GS − S0 | -0.027430 | [-0.037956, -0.017326] | [-0.042224, -0.012635] | 19 / 0 / 45 | 254 / 312 |
| 6 | GL − F0 | +0.002767 | [-0.004831, +0.009354] | [-0.007222, +0.012756] | 35 / 0 / 29 | 206 / 208 |
| 7 | GF − F0 | -0.029918 | [-0.039836, -0.020250] | [-0.043900, -0.015937] | 18 / 0 / 46 | 302 / 346 |
| 8 | S0 − F0 | +0.000384 | [-0.002170, +0.002918] | [-0.003235, +0.004003] | 26 / 0 / 38 | 47 / 66 |
| 9 | F0 − R0 | -0.000776 | [-0.002040, +0.000505] | [-0.002574, +0.001023] | 25 / 0 / 39 | 29 / 27 |
| 10 | GL − R0, 0–31 | -0.011693 | [-0.022870, -0.001338] | [-0.026890, +0.003505] | 17 / 0 / 47 | 15 / 22 |
| 11 | GL − R0, 32–255 | +0.003946 | [-0.004300, +0.011442] | [-0.007127, +0.015019] | 36 / 0 / 28 | 197 / 190 |
| 12 | GL − R0, far repeats | -0.003196 | [-0.004123, -0.002419] | [-0.004413, -0.001979] | 2 / 3 / 59 | 1 / 3 |
| 13 | GL − R0, first occurrences | -0.004750 | [-0.005937, -0.003704] | [-0.006339, -0.003161] | 1 / 3 / 60 | 4 / 0 |

## Loss gains and changed hits by domain

Each cell gives loss gain and fixed / lost predictions.

| Contrast | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| GL − R0 | -0.001418 · 46 / 42 | +0.007638 · 53 / 70 | +0.003834 · 61 / 53 | -0.002091 · 52 / 47 |
| GR − R0 | -0.016693 · 93 / 66 | -0.054542 · 65 / 96 | -0.031149 · 75 / 82 | -0.027738 · 80 / 103 |
| C − R0 | +0.003896 · 158 / 157 | -0.014898 · 157 / 247 | +0.044149 · 206 / 179 | +0.098495 · 242 / 198 |
| GL − S0 | +0.000670 · 39 / 33 | +0.004906 · 47 / 55 | +0.002687 · 53 / 44 | +0.001267 · 49 / 39 |
| GS − S0 | -0.012021 · 72 / 66 | -0.048826 · 61 / 83 | -0.025793 · 56 / 70 | -0.023079 · 65 / 93 |
| GL − F0 | -0.001833 · 42 / 41 | +0.011508 · 51 / 72 | +0.003661 · 59 / 51 | -0.002270 · 54 / 44 |
| GF − F0 | -0.014609 · 86 / 74 | -0.048952 · 70 / 97 | -0.031714 · 69 / 80 | -0.024398 · 77 / 95 |
| S0 − F0 | -0.002503 · 10 / 15 | +0.006602 · 16 / 29 | +0.000974 · 14 / 15 | -0.003536 · 7 / 7 |
| F0 − R0 | +0.000415 · 7 / 4 | -0.003870 · 8 / 4 | +0.000173 · 9 / 9 | +0.000179 · 5 / 10 |
| GL − R0, 0–31 | -0.018559 · 6 / 8 | -0.011008 · 4 / 5 | -0.009617 · 3 / 5 | -0.007588 · 2 / 4 |
| GL − R0, 32–255 | +0.001031 · 40 / 34 | +0.010302 · 49 / 65 | +0.005756 · 58 / 48 | -0.001305 · 50 / 43 |
| GL − R0, far repeats | -0.004019 · 1 / 2 | -0.005285 · 0 / 1 | -0.002206 · 0 / 0 | -0.001272 · 0 / 0 |
| GL − R0, first occurrences | -0.005420 · 0 / 0 | -0.007412 · 1 / 0 | -0.004387 · 2 / 0 | -0.001781 · 1 / 0 |
