# Longer lexical history with local semantic keys

All twelve paths predict the same final 256 targets in each of 64 reused 16K histories under the accepted prefix. Loss is in nats per target.

For LL through GR the neural input and semantic keys cover 4K positions. The first letter selects local (L) or 16K (G) lexical history. The global version replaces the local lexical logit correction in the local reader with the longer bounded one. The second letter denotes lexical only (L), one semantic search (S), a second search at the same address (F) or a second search with feedback (R).

C uses a 4K neural input with 16K calibrated copy. X is the crossed contextual reader with local keys and extended lexical history. B uses the bounded feedback reader with 16K neural input. T is the full 16K contextual reader.

## Paired loss contrasts

Positive simple differences favor the right reader. W/T/L counts positive, zero and negative document differences. Fixed / lost counts changes in greedy correctness from left to right. Rows 12 and 13 use the full denominator, including zero contributions on documents without that type of target.

All 14 contrasts share joint 95% limits from 20,000 paired document resamples within domains, seed 177313. The maximum standardized absolute deviation has critical value 2.8098699. A dagger marks an effect constant within domains.

| Row | Contrast | Mean | Pointwise 95% | Joint 95% | W/T/L | Fixed / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | LL − GL | +0.089321 | [+0.048209, +0.140847] | [+0.022005, +0.156637] | 47 / 0 / 17 | 394 / 188 |
| 2 | LS − GS | +0.081389 | [+0.041161, +0.131876] | [+0.015478, +0.147300] | 45 / 0 / 19 | 411 / 218 |
| 3 | LF − GF | +0.079928 | [+0.039711, +0.130351] | [+0.014003, +0.145852] | 45 / 0 / 19 | 389 / 217 |
| 4 | LR − GR | +0.079884 | [+0.039710, +0.130313] | [+0.013979, +0.145788] | 44 / 0 / 20 | 404 / 222 |
| 5 | GL − GR | +0.034522 | [+0.023205, +0.046700] | [+0.017682, +0.051361] | 47 / 0 / 17 | 348 / 314 |
| 6 | GS − GF | +0.002873 | [-0.001678, +0.007327] | [-0.003520, +0.009266] | 36 / 0 / 28 | 100 / 133 |
| 7 | GF − GR | +0.001836 | [-0.000745, +0.004554] | [-0.001979, +0.005652] | 35 / 0 / 29 | 60 / 68 |
| 8 | C − GR | +0.065441 | [+0.035970, +0.093471] | [+0.024256, +0.106626] | 50 / 0 / 14 | 787 / 771 |
| 9 | GR − X | +0.191263 | [+0.149744, +0.236210] | [+0.129519, +0.253006] | 58 / 0 / 6 | 1,180 / 630 |
| 10 | GR − B | +0.011960 | [+0.003972, +0.020354] | [+0.000147, +0.023773] | 42 / 0 / 22 | 327 / 315 |
| 11 | GR − T | +0.329304 | [+0.283857, +0.379871] | [+0.260205, +0.398403] | 64 / 0 / 0 | 1,242 / 546 |
| 12 | LR − GR, beyond 4,096 | +0.024128 | [+0.009685, +0.044178] | [-0.001320, +0.049575] | 41 / 3 / 20 | — |
| 13 | LR − GR, unseen | -0.005875 | [-0.006946, -0.004884] | [-0.007351, -0.004400] | 0 / 3 / 61 | — |
| 14 | (LR − GR) − (LF − GF) | -0.000044 | [-0.000460, +0.000301] | [-0.000594, +0.000506] | 31 / 0 / 33 | — |

## Development checks

Checks use unrounded simultaneous bounds. Constant contrasts cannot pass. A distant repeat is a descriptive category. These results cannot establish causal reliance on earlier text or an end-to-end speedup.

| Check | Rows | Criterion | Met |
| --- | ---: | ---: | ---: |
| Complementary gains | 4 and 5 | Both means ≥ 0.01 and lower bounds > 0 | Yes |
| Feedback | 7 | Mean ≥ 0.002 and lower bound > 0 | No |
| Gain over calibrated copy | 8 | Mean ≥ 0.01 and lower bound > 0 | Yes |
| Gain on distant repeats | 4 and 12 | Both lower bounds > 0 | No |
| Gap to X | 9 | Upper bound < 0.05 | No |
| Gap to B | 10 | Upper bound < 0.05 | Yes |
| Gap to T | 11 | Upper bound < 0.05 | No |

## Loss differences by domain

| Contrast | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| LL − GL | +0.033710 | +0.208226 | +0.025138 | +0.090211 |
| LS − GS | +0.028028 | +0.198024 | +0.020509 | +0.078995 |
| LF − GF | +0.027280 | +0.196281 | +0.019767 | +0.076382 |
| LR − GR | +0.027423 | +0.196624 | +0.019899 | +0.075588 |
| GL − GR | +0.015275 | +0.062181 | +0.034983 | +0.025648 |
| GS − GF | +0.000086 | +0.006728 | +0.006896 | -0.002217 |
| GF − GR | +0.002498 | +0.001721 | -0.000392 | +0.003519 |
| C − GR | +0.020589 | +0.039644 | +0.075298 | +0.126233 |
| GR − X | +0.155315 | +0.207616 | +0.161029 | +0.241091 |
| GR − B | +0.007815 | +0.007393 | +0.008657 | +0.023975 |
| GR − T | +0.297387 | +0.393563 | +0.267553 | +0.358713 |
| LR − GR, beyond 4,096 | +0.019458 | +0.066820 | +0.007421 | +0.002811 |
| LR − GR, unseen | -0.008150 | -0.005755 | -0.005210 | -0.004386 |
| (LR − GR) − (LF − GF) | +0.000143 | +0.000343 | +0.000132 | -0.000794 |

## Prior occurrences

After prediction, the target's last occurrence in the full 16K history determines its group. Across boundary means outside the crop and at most 4,096 positions back. Unseen means no earlier occurrence. The counts in the headings sum to 16,384. Each cell divides the group's summed gain by 16,384, so each row sums to its overall mean before rounding.

| Contrast | Inside crop (14,174) | Across boundary (24) | Beyond 4,096 (946) | Unseen (1,240) | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| LL − GL | +0.069674 | +0.000818 | +0.024435 | -0.005606 | +0.089321 |
| LS − GS | +0.062280 | +0.000774 | +0.024139 | -0.005804 | +0.081389 |
| LF − GF | +0.060906 | +0.000777 | +0.024096 | -0.005851 | +0.079928 |
| LR − GR | +0.060854 | +0.000777 | +0.024128 | -0.005875 | +0.079884 |
| GL − GR | +0.046422 | -0.000096 | -0.004967 | -0.006838 | +0.034522 |
| GS − GF | +0.006717 | -0.000031 | -0.001676 | -0.002138 | +0.002873 |
| GF − GR | +0.001838 | -0.000003 | +0.000141 | -0.000140 | +0.001836 |
| C − GR | +0.098371 | -0.000099 | -0.014751 | -0.018079 | +0.065441 |
| GR − X | +0.309445 | -0.003607 | -0.092112 | -0.022463 | +0.191263 |
| GR − B | +0.008785 | -0.000096 | +0.003955 | -0.000684 | +0.011960 |
| GR − T | +0.324429 | +0.000678 | +0.030029 | -0.025831 | +0.329304 |

Each cell below gives the within-group mean and the fixed / lost counts. A dash indicates an empty group.

| Contrast | Inside crop | Across boundary | Beyond 4,096 | Unseen |
| --- | ---: | ---: | ---: | ---: |
| LL − GL | +0.080537 · 352 / 180 | +0.558726 · 2 / 0 | +0.423191 · 40 / 5 | -0.074067 · 0 / 3 |
| LS − GS | +0.071991 · 370 / 213 | +0.528307 · 1 / 0 | +0.418066 · 40 / 4 | -0.076682 · 0 / 1 |
| LF − GF | +0.070402 · 350 / 213 | +0.530278 · 1 / 0 | +0.417330 · 38 / 4 | -0.077311 · 0 / 0 |
| LR − GR | +0.070342 · 365 / 218 | +0.530705 · 1 / 0 | +0.417871 · 38 / 4 | -0.077632 · 0 / 0 |
| GL − GR | +0.053660 · 339 / 311 | -0.065571 · 0 / 0 | -0.086021 · 4 / 3 | -0.090348 · 5 / 0 |
| GS − GF | +0.007765 · 98 / 132 | -0.020894 · 0 / 0 | -0.029031 · 1 / 1 | -0.028243 · 1 / 0 |
| GF − GR | +0.002125 · 60 / 68 | -0.001806 · 0 / 0 | +0.002438 · 0 / 0 | -0.001849 · 0 / 0 |
| C − GR | +0.113709 · 771 / 733 | -0.067523 · 0 / 1 | -0.255483 · 12 / 32 | -0.238882 · 4 / 5 |
| GR − X | +0.357693 · 1,175 / 533 | -2.462171 · 0 / 3 | -1.595317 · 2 / 80 | -0.296801 · 3 / 14 |
| GR − B | +0.010154 · 307 / 304 | -0.065504 · 0 / 0 | +0.068498 · 15 / 8 | -0.009033 · 5 / 3 |
| GR − T | +0.375013 · 1,197 / 516 | +0.462556 · 1 / 0 | +0.520080 · 38 / 16 | -0.341307 · 6 / 14 |

## Matched reader scores

Domain columns show mean loss and number of correct predictions.

| Path | Loss | Correct | Top one | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LL | 3.093386 | 7,316 | 44.653% | 3.469010 · 1,643 | 3.873886 · 1,620 | 2.650012 · 2,027 | 2.380637 · 2,026 |
| LS | 3.055642 | 7,404 | 45.190% | 3.450637 · 1,646 | 3.809951 · 1,640 | 2.616903 · 2,054 | 2.345076 · 2,064 |
| LF | 3.051307 | 7,392 | 45.117% | 3.449803 · 1,640 | 3.801481 · 1,640 | 2.609265 · 2,052 | 2.344680 · 2,060 |
| LR | 3.049427 | 7,374 | 45.007% | 3.447447 · 1,630 | 3.800104 · 1,644 | 2.609790 · 2,052 | 2.340367 · 2,048 |
| GL | 3.004065 | 7,522 | 45.911% | 3.435299 · 1,662 | 3.665660 · 1,726 | 2.624874 · 2,040 | 2.290427 · 2,094 |
| GS | 2.974253 | 7,597 | 46.368% | 3.422608 · 1,662 | 3.611928 · 1,740 | 2.596394 · 2,063 | 2.266081 · 2,132 |
| GF | 2.971380 | 7,564 | 46.167% | 3.422523 · 1,651 | 3.605200 · 1,732 | 2.589498 · 2,059 | 2.268298 · 2,122 |
| GR | 2.969543 | 7,556 | 46.118% | 3.420024 · 1,639 | 3.603479 · 1,740 | 2.589890 · 2,055 | 2.264779 · 2,122 |
| C | 3.034984 | 7,540 | 46.021% | 3.440613 · 1,665 | 3.643123 · 1,799 | 2.665189 · 2,021 | 2.391012 · 2,055 |
| X | 2.778280 | 8,106 | 49.475% | 3.264710 · 1,765 | 3.395863 · 1,875 | 2.428862 · 2,190 | 2.023688 · 2,276 |
| B | 2.957583 | 7,568 | 46.191% | 3.412209 · 1,665 | 3.596086 · 1,725 | 2.581234 · 2,052 | 2.240804 · 2,126 |
| T | 2.640240 | 8,252 | 50.366% | 3.122638 · 1,777 | 3.209916 · 1,963 | 2.322338 · 2,207 | 1.906066 · 2,305 |
