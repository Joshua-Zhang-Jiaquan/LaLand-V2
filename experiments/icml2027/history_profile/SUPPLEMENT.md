# What the added history changes

[Findings](README.md) · [Primary comparisons](TABLES.md) · [Group definitions](DESIGN.md)

Both flat checkpoints score the same last 256 tokens in 64 reused development texts. F1 learned with one query and F2 with two. Each table reports nats per target. In the first table lower loss is better. Subsequent gain tables subtract the 16K loss from the 4K loss for whichever input changes. The model and lookup start each view with a fresh state. Both see the accepted prefix, including earlier suffix tokens.

## Readers and controls

The width gives the neural input including the suffix. The lookup uses the same width except where marked. Each domain has 4,096 scored targets. The 4K model with a 16K calibrated lookup supplies likelihood alone, so its results appear only in the primary table and gain breakdowns.

| Model and reader | Loss | Correct | Top one | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 4K · Native | 3.490894 | 6,347 | 38.739% | 3.788602 | 4.469481 | 2.963748 | 2.741744 |
| F1 4K · Sparse edit | 3.013840 | 7,581 | 46.271% | 3.366857 | 3.785876 | 2.589907 | 2.312719 |
| F1 4K · Full lexical | 3.197035 | 7,250 | 44.250% | 3.618182 | 4.055061 | 2.694373 | 2.420524 |
| F1 4K · Shared gate | 2.923584 | 7,613 | 46.466% | 3.315545 | 3.663733 | 2.516109 | 2.198949 |
| F1 4K · Neural cache | 3.031901 | 7,194 | 43.909% | 3.413628 | 3.827579 | 2.592876 | 2.293521 |
| F1 4K · Separate confidence | 2.796778 | 7,883 | 48.114% | 3.221552 | 3.520466 | 2.389523 | 2.055571 |
| F1 4K · Calibrated copy | 3.127665 | 7,345 | 44.830% | 3.472519 | 3.908987 | 2.683252 | 2.445902 |
| F1 4K · Contextual | 2.797475 | 7,912 | 48.291% | 3.224968 | 3.522520 | 2.385501 | 2.056910 |
| F1 16K · Native | 3.493917 | 6,384 | 38.965% | 3.794656 | 4.469611 | 2.972321 | 2.739079 |
| F1 16K · Sparse edit | 2.922769 | 7,864 | 47.998% | 3.337926 | 3.562381 | 2.568824 | 2.221946 |
| F1 16K · Full lexical | 2.825484 | 7,880 | 48.096% | 3.255035 | 3.444744 | 2.491775 | 2.110381 |
| F1 16K · Shared gate | 2.800302 | 7,898 | 48.206% | 3.238819 | 3.403726 | 2.476411 | 2.082254 |
| F1 16K · Neural cache | 2.943969 | 7,304 | 44.580% | 3.369940 | 3.646682 | 2.556435 | 2.202817 |
| F1 16K · Separate confidence | 2.649241 | 8,205 | 50.079% | 3.132630 | 3.226633 | 2.324091 | 1.913610 |
| F1 16K · Calibrated copy | 3.045854 | 7,571 | 46.210% | 3.455876 | 3.669474 | 2.663975 | 2.394090 |
| F1 16K · Contextual | 2.646721 | 8,229 | 50.226% | 3.133607 | 3.221974 | 2.319910 | 1.911394 |
| F1 16K · Calibrated 4K lookup | 3.128780 | 7,363 | 44.940% | 3.479690 | 3.902998 | 2.689090 | 2.443341 |
| F2 4K · Native | 3.480758 | 6,364 | 38.843% | 3.791122 | 4.429157 | 2.966202 | 2.736553 |
| F2 4K · Sparse edit | 3.007354 | 7,599 | 46.381% | 3.362209 | 3.762639 | 2.590784 | 2.313785 |
| F2 4K · Full lexical | 3.193131 | 7,237 | 44.171% | 3.610986 | 4.047957 | 2.696377 | 2.417205 |
| F2 4K · Shared gate | 2.920794 | 7,633 | 46.588% | 3.309489 | 3.652339 | 2.520438 | 2.200908 |
| F2 4K · Neural cache | 3.024810 | 7,169 | 43.756% | 3.402983 | 3.812014 | 2.591151 | 2.293091 |
| F2 4K · Separate confidence | 2.792853 | 7,890 | 48.157% | 3.216647 | 3.505702 | 2.392051 | 2.057011 |
| F2 4K · Calibrated copy | 3.120826 | 7,313 | 44.635% | 3.465702 | 3.885758 | 2.687699 | 2.444145 |
| F2 4K · Contextual | 2.793136 | 7,962 | 48.596% | 3.216190 | 3.510413 | 2.389597 | 2.056343 |
| F2 16K · Native | 3.479843 | 6,361 | 38.824% | 3.788378 | 4.429172 | 2.974024 | 2.727801 |
| F2 16K · Sparse edit | 2.917741 | 7,863 | 47.992% | 3.331158 | 3.545347 | 2.573744 | 2.220715 |
| F2 16K · Full lexical | 2.823799 | 7,878 | 48.083% | 3.248719 | 3.444738 | 2.496233 | 2.105506 |
| F2 16K · Shared gate | 2.798497 | 7,920 | 48.340% | 3.231961 | 3.400705 | 2.483456 | 2.077865 |
| F2 16K · Neural cache | 2.934823 | 7,351 | 44.867% | 3.359805 | 3.622652 | 2.555225 | 2.201611 |
| F2 16K · Separate confidence | 2.642820 | 8,244 | 50.317% | 3.120712 | 3.218168 | 2.323350 | 1.909049 |
| F2 16K · Calibrated copy | 3.040960 | 7,539 | 46.014% | 3.445122 | 3.656069 | 2.672658 | 2.389990 |
| F2 16K · Contextual | 2.640240 | 8,252 | 50.366% | 3.122638 | 3.209916 | 2.322338 | 1.906066 |
| F2 16K · Calibrated 4K lookup | 3.120477 | 7,339 | 44.794% | 3.470119 | 3.881649 | 2.694196 | 2.435945 |

## How far back did the target appear?

Only the last earlier occurrence of the target ID counts. The first prediction has 3,840 visible positions in the 4K crop. This makes a boundary group possible. Group assignment uses the next label after scoring. It has no effect on predictions.

| Last occurrence | Targets | Share | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inside crop | 14,174 | 86.511% | 3,374 | 3,401 | 3,569 | 3,830 |
| Across boundary | 24 | 0.146% | 9 | 6 | 3 | 6 |
| Beyond 4,096 | 946 | 5.774% | 313 | 300 | 205 | 128 |
| Unseen | 1,240 | 7.568% | 400 | 389 | 319 | 132 |

## Contribution to the overall gain

Each group column divides the sum of differences for that group by 16,384. The four columns add to the overall gain before rounding. The last column counts greedy corrections and regressions in that order. A dash means unavailable. Index rows vary only the calibrated lookup, model rows vary only the neural input, and the two contextual rows vary both.

| Model and change | Overall | Inside crop | Across boundary | Beyond 4,096 | Unseen | Fixed / broken |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 · Native | -0.003023 | -0.005109 | -0.000057 | +0.002913 | -0.000770 | 198 / 161 |
| F1 · Contextual | +0.150754 | +0.098011 | +0.001955 | +0.068425 | -0.017637 | 714 / 397 |
| F1 · Separate confidence | +0.147537 | +0.109339 | +0.001596 | +0.061567 | -0.024965 | 718 / 396 |
| F1 · Index with 4K model | +0.089102 | +0.061270 | +0.000561 | +0.029048 | -0.001777 | — |
| F1 · Index with 16K model | +0.082926 | +0.056451 | +0.000578 | +0.027704 | -0.001807 | 467 / 259 |
| F1 · Model with 16K index | -0.007290 | -0.007513 | -0.000033 | +0.001234 | -0.000978 | — |
| F2 · Native | +0.000915 | -0.001224 | -0.000177 | +0.003002 | -0.000686 | 186 / 189 |
| F2 · Contextual | +0.152896 | +0.101288 | +0.001990 | +0.067063 | -0.017445 | 698 / 408 |
| F2 · Separate confidence | +0.150033 | +0.112597 | +0.001645 | +0.060449 | -0.024658 | 720 / 366 |
| F2 · Index with 4K model | +0.085842 | +0.059445 | +0.000557 | +0.027700 | -0.001861 | — |
| F2 · Index with 16K model | +0.079518 | +0.054247 | +0.000583 | +0.026444 | -0.001756 | 471 / 271 |
| F2 · Model with 16K index | -0.005975 | -0.006393 | -0.000149 | +0.001351 | -0.000785 | — |

## Mean gain within each group

Here each group uses its own denominator. A large mean on a small group can have a modest impact on the overall mean. This split measures repeat distance. It does not establish that retrieving a particular item was necessary.

| Model and change | Inside crop | Across boundary | Beyond 4,096 | Unseen |
| --- | ---: | ---: | ---: | ---: |
| F1 · Native | -0.005906 | -0.038721 | +0.050447 | -0.010170 |
| F1 · Contextual | +0.113292 | +1.334310 | +1.185069 | -0.233031 |
| F1 · Separate confidence | +0.126388 | +1.089846 | +1.066286 | -0.329862 |
| F1 · Index with 4K model | +0.070824 | +0.382691 | +0.503084 | -0.023481 |
| F1 · Index with 16K model | +0.065253 | +0.394497 | +0.479820 | -0.023880 |
| F1 · Model with 16K index | -0.008685 | -0.022805 | +0.021377 | -0.012920 |
| F2 · Native | -0.001415 | -0.120743 | +0.051989 | -0.009066 |
| F2 · Contextual | +0.117081 | +1.358754 | +1.161480 | -0.230501 |
| F2 · Separate confidence | +0.130153 | +1.123195 | +1.046929 | -0.325808 |
| F2 · Index with 4K model | +0.068714 | +0.380580 | +0.479734 | -0.024586 |
| F2 · Index with 16K model | +0.062705 | +0.397749 | +0.457984 | -0.023196 |
| F2 · Model with 16K index | -0.007390 | -0.101500 | +0.023398 | -0.010367 |

## Gain within each domain

| Model and change | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| F1 · Native | -0.006054 | -0.000130 | -0.008573 | +0.002665 |
| F1 · Contextual | +0.091361 | +0.300545 | +0.065592 | +0.145516 |
| F1 · Separate confidence | +0.088923 | +0.293834 | +0.065432 | +0.141961 |
| F1 · Index with 4K model | +0.024090 | +0.252075 | +0.025007 | +0.055234 |
| F1 · Index with 16K model | +0.023814 | +0.233525 | +0.025116 | +0.049251 |
| F1 · Model with 16K index | -0.007446 | -0.012561 | -0.005730 | -0.003423 |
| F2 · Native | +0.002744 | -0.000015 | -0.007821 | +0.008752 |
| F2 · Contextual | +0.093552 | +0.300497 | +0.067259 | +0.150276 |
| F2 · Separate confidence | +0.095935 | +0.287534 | +0.068701 | +0.147962 |
| F2 · Index with 4K model | +0.025089 | +0.242635 | +0.022510 | +0.053132 |
| F2 · Index with 16K model | +0.024997 | +0.225579 | +0.021538 | +0.045956 |
| F2 · Model with 16K index | -0.004509 | -0.012946 | -0.007469 | +0.001023 |

## Work and storage per history

The state arrays have 640 features per position. The dense address matrix uses 256 plus two rows, stored as FP32. Visible positions sum the prefix lengths over all 256 predictions. These are separate materialized arrays and dimensions of the offline reference. Neither their sum nor a single one measures peak memory or the size of an optimized serving index.

| Width | Visible positions | BF16 states, MiB | FP32 states, MiB | FP32 addresses, MiB | Query cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 1,015,680 | 5.00000 | 10.00000 | 4.03125 | 1,048,576 |
| 16K | 4,161,408 | 20.00000 | 40.00000 | 16.12500 | 4,194,304 |

## Offline medians in seconds per text

The shared CPU ran other work during these measurements. Wall time includes scheduling delays. Captures include native scoring and feature collection. The archived F2 16K capture has a rounded wall clock and no CPU clock. The 25 external variants ran together from each stored prefix. Their joint time cannot be divided by 25 to estimate a single request. Calibrated lookup clocks start with the native trace already available. See the [serial CPU requests](../calibrated_latency/TABLES.md) for a separate workload.

| View | Capture wall | Capture CPU | All 25 wall | All 25 CPU | Calibrated CPU | 4K crop CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 4K | 30.5924 | 9.4736 | 3.8466 | 1.2297 | 0.0244 | — |
| F1 16K | 96.9028 | 29.2294 | 13.9045 | 4.0775 | 0.0419 | 0.0280 |
| F2 4K | 30.0125 | 9.7452 | 4.6969 | 1.2735 | 0.0249 | — |
| F2 16K | 86.1050 | — | 11.6114 | 3.4917 | 0.0412 | 0.0279 |

## Independent replay

The full-prefix [reference](../history_reference/README.md) recomputed 131,072 calibrated losses across the two models and four width combinations. The largest absolute discrepancy was 2.24e-14 nats. These are repeated calculations on the same 16,384 labels. The paired uncertainty in [the primary tables](TABLES.md) resamples whole documents within each domain. All subgroup findings here are descriptive.
