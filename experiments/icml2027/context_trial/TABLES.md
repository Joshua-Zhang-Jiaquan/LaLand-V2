# External predictions on the same F2 histories

[Interpretation](README.md) · [Protocol](DESIGN.md) · [Aggregate](result.json)

All eight predictors use the trained F2 pointer at step 11,778. Each scores 256 next tokens under the true prefix on each of 64 familiar 16K development texts. Each domain contributes 4,096 targets. Lower negative log likelihood (NLL) is better.

| Reader | NLL | Top one | Correct | English | Chinese | Math | QA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native F2 | 3.479843 | 38.824% | 6,361 | 3.788378 | 4.429172 | 2.974024 | 2.727801 |
| Sparse edit | 2.917741 | 47.992% | 7,863 | 3.331158 | 3.545347 | 2.573744 | 2.220715 |
| Full lexical | 2.823799 | 48.083% | 7,878 | 3.248719 | 3.444738 | 2.496233 | 2.105506 |
| Shared gate | 2.798497 | 48.340% | 7,920 | 3.231961 | 3.400705 | 2.483456 | 2.077865 |
| Neural cache | 2.934823 | 44.867% | 7,351 | 3.359805 | 3.622652 | 2.555225 | 2.201611 |
| Separate address | 2.642820 | 50.317% | 8,244 | 3.120712 | 3.218168 | 2.323350 | 1.909049 |
| Calibrated copy | 3.040960 | 46.014% | 7,539 | 3.445122 | 3.656069 | 2.672658 | 2.389990 |
| Contextual | 2.640240 | 50.366% | 8,252 | 3.122638 | 3.209916 | 2.322338 | 1.906066 |

## Paired loss gains

Positive differences favor the contextual reader. The interval is pointwise. The p value uses Holm correction across all seven comparisons. A pass requires at least 0.01 nats, a lower limit above zero and an adjusted p value below 0.05.

| Control | NLL gain | 95% interval | Documents won / lost / tied | Adjusted p | Pass |
|---|---:|---:|---:|---:|---|
| Native F2 | +0.839604 | [+0.689683, +0.998864] | 64 / 0 / 0 | 0.0000700 | Yes |
| Sparse edit | +0.277502 | [+0.240565, +0.319152] | 64 / 0 / 0 | 0.0000700 | Yes |
| Full lexical | +0.183560 | [+0.160339, +0.209235] | 64 / 0 / 0 | 0.0000700 | Yes |
| Shared gate | +0.158257 | [+0.132834, +0.185399] | 63 / 1 / 0 | 0.0000700 | Yes |
| Neural cache | +0.294584 | [+0.243835, +0.351439] | 64 / 0 / 0 | 0.0000700 | Yes |
| Separate address | +0.002580 | [-0.001963, +0.007158] | 37 / 27 / 0 | 0.2845472 | No |
| Calibrated copy | +0.400720 | [+0.354115, +0.449251] | 64 / 0 / 0 | 0.0000700 | Yes |

## Greedy changes

Gains are percentage points for contextual minus control. The last two columns count positions corrected and broken by the contextual reader. Accuracy has its own seven-comparison family.

| Control | Gain (pp) | 95% interval (pp) | Adjusted p | Corrected | Regressed |
|---|---:|---:|---:|---:|---:|
| Native F2 | +11.5417 | [+9.1675, +14.0991] | 0.0000700 | 2,450 | 559 |
| Sparse edit | +2.3743 | [+1.7700, +3.0151] | 0.0000700 | 874 | 485 |
| Full lexical | +2.2827 | [+1.7578, +2.8625] | 0.0000700 | 839 | 465 |
| Shared gate | +2.0264 | [+1.5564, +2.5513] | 0.0000700 | 775 | 443 |
| Neural cache | +5.4993 | [+4.1870, +6.9885] | 0.0000700 | 1,368 | 467 |
| Separate address | +0.0488 | [-0.1770, +0.2687] | 0.7116829 | 236 | 228 |
| Calibrated copy | +4.3518 | [+3.7415, +4.9866] | 0.0000700 | 1,254 | 541 |

## Domain differences

Each cell gives the loss gain in nats followed by the top-one change in percentage points. These are descriptive.

| Control | English | Chinese | Math | QA |
|---|---:|---:|---:|---:|
| Native F2 | +0.665740 / +7.031 | +1.219256 / +16.992 | +0.651686 / +9.888 | +0.821734 / +12.256 |
| Sparse edit | +0.208520 / +1.074 | +0.335431 / +2.661 | +0.251407 / +2.734 | +0.314649 / +3.027 |
| Full lexical | +0.126082 / +0.928 | +0.234822 / +2.856 | +0.173895 / +2.832 | +0.199440 / +2.515 |
| Shared gate | +0.109324 / +1.196 | +0.190789 / +2.612 | +0.161118 / +2.197 | +0.171799 / +2.100 |
| Neural cache | +0.237167 / +3.149 | +0.412736 / +7.251 | +0.232887 / +5.225 | +0.295544 / +6.372 |
| Separate address | -0.001926 / +0.000 | +0.008252 / +0.146 | +0.001013 / +0.049 | +0.002983 / +0.000 |
| Calibrated copy | +0.322485 / +2.759 | +0.446153 / +4.248 | +0.350320 / +4.492 | +0.483923 / +5.908 |

## Offline work per document

Times in seconds include the work indicated in each row. The native trace records wall time only. The external suite shares work between 25 readers. Its total cannot be used as the cost of any one reader.

| Measurement | Median | Min | Max | Sum |
|---|---:|---:|---:|---:|
| Native capture with features, wall | 86.1050 | 49.5200 | 162.2000 | 5466.3400 |
| All 25 external scores, wall | 11.6114 | 8.2185 | 18.3974 | 773.1874 |
| All 25 external scores, process CPU | 3.4917 | 2.7386 | 4.9491 | 228.7835 |
| Full calibrated lookup, wall | 0.1102 | 0.0266 | 0.3091 | 8.2736 |
| Full calibrated lookup, process CPU | 0.0412 | 0.0267 | 0.0893 | 2.7906 |
| Cropped lookup, wall | 0.0942 | 0.0236 | 0.1054 | 5.3688 |
| Cropped lookup, process CPU | 0.0279 | 0.0193 | 0.0425 | 1.7620 |

## Calibrated lookup counts

Both rows keep 16K neural input. Ambiguous positions are possible greedy ties after accounting for rounding of the stored native log probabilities.

| Lookup | Exact | Short | Empty | Ambiguous |
|---|---:|---:|---:|---:|
| 16K | 5,126 | 10,014 | 1,244 | 13 |
| 4K | 4,101 | 10,066 | 2,217 | 10 |
