# Address, coefficient and external lookup comparisons

Paired development panel of 64 histories and 16,384 targets. Losses are in nats per target. The first letter in a two-letter name selects the address (F original, R revised, P rotated-flip placebo). The second selects the fitted coefficients. A trailing 4 restricts only the external index to the final 4K of 16K, holding the full neural states and each reader’s 16K head fixed.

## Paired loss effects

All 13 contrasts share 20,000 domain-stratified whole-document bootstrap draws (PCG64 seed 177313). The 95% intervals are pointwise percentiles and simultaneous standardized bands. A positive difference favors the subtracted reader. Effect 11 compares the lookup gains for R and F. Effects 12 and 13 use zero outside early-only targets and retain all 256 positions per history.

| Effect | Mean | Pointwise 95% | Simultaneous 95% | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. FF-RF | 0.000014 | [-0.003031, 0.002992] | [-0.004115, 0.004144] | 0.005871 | -0.000976 | -0.001046 | -0.003793 |
| 2. FR-RR | 0.000080 | [-0.002986, 0.003080] | [-0.004070, 0.004230] | 0.005891 | -0.000951 | -0.000896 | -0.003725 |
| 3. PF-RF | 0.003406 | [0.001278, 0.005650] | [0.000414, 0.006397] | 0.006334 | 0.003647 | 0.002116 | 0.001525 |
| 4. PR-RR | 0.003468 | [0.001341, 0.005711] | [0.000476, 0.006459] | 0.006387 | 0.003690 | 0.002202 | 0.001592 |
| 5. FF-FR | 0.000238 | [0.000071, 0.000415] | [0.000003, 0.000473] | 0.000137 | 0.000421 | -0.000121 | 0.000516 |
| 6. RF-RR | 0.000304 | [0.000141, 0.000477] | [0.000074, 0.000534] | 0.000157 | 0.000445 | 0.000029 | 0.000584 |
| 7. L4-L | 0.080811 | [0.042197, 0.129518] | [0.020006, 0.141616] | 0.033434 | 0.191404 | 0.022973 | 0.075434 |
| 8. S4-S | 0.085093 | [0.043809, 0.137174] | [0.020218, 0.149967] | 0.031090 | 0.201167 | 0.026135 | 0.081979 |
| 9. F4-FF | 0.084776 | [0.043482, 0.137243] | [0.019657, 0.149894] | 0.031416 | 0.199372 | 0.026177 | 0.082139 |
| 10. R4-RR | 0.084359 | [0.043183, 0.136162] | [0.019919, 0.148799] | 0.030803 | 0.199965 | 0.027603 | 0.079063 |
| 11. (R4-RR)-(F4-FF) | -0.000417 | [-0.002849, 0.002083] | [-0.003828, 0.002994] | -0.000613 | 0.000593 | 0.001427 | -0.003076 |
| 12. (R4-RR) × early | 0.025514 | [0.010042, 0.047348] | [-0.000788, 0.051817] | 0.021770 | 0.066026 | 0.009789 | 0.004473 |
| 13. ((R4-RR)-(F4-FF)) × early | 0.000607 | [-0.000082, 0.001388] | [-0.000398, 0.001612] | 0.001640 | -0.000069 | 0.000908 | -0.000050 |

† A fixed effect is descriptive and cannot satisfy either check. Checks require strictly positive simultaneous lower bounds before rounding.

- Isolated address check (1–4) **unmet**
- Distant lookup check for R (10 and 12) **unmet**

These development checks concern the supplied panel. They do not establish neural use of distant evidence or generalization.

## Descriptive split of FF minus RR

The address contribution averages effects 1 and 2. The coefficient contribution averages effects 5 and 6. Their sum is checked within each document.

| Contribution | Mean | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Address | 0.000047 | 0.005881 | -0.000963 | -0.000971 | -0.003759 |
| Coefficients | 0.000271 | 0.000147 | 0.000433 | -0.000046 | 0.000550 |
| FF-RR | 0.000318 | 0.006029 | -0.000530 | -0.001017 | -0.003209 |

## Reader means

Domain cells give loss and top-one accuracy.

| Reader | Loss | Hits | Top one | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 3.005661 | 7510 | 45.84% | 3.433776 / 40.70% | 3.672778 / 42.02% | 2.628709 / 49.34% | 2.287383 / 51.29% |
| S | 2.963880 | 7586 | 46.30% | 3.419337 / 40.82% | 3.607098 / 42.26% | 2.586022 / 50.24% | 2.243063 / 51.88% |
| FF | 2.957901 | 7579 | 46.26% | 3.418237 / 40.55% | 3.595556 / 42.19% | 2.580217 / 50.27% | 2.237595 / 52.03% |
| FR | 2.957663 | 7582 | 46.28% | 3.418100 / 40.65% | 3.595136 / 42.11% | 2.580338 / 50.27% | 2.237079 / 52.08% |
| RF | 2.957887 | 7575 | 46.23% | 3.412366 / 40.62% | 3.596532 / 42.29% | 2.581263 / 50.07% | 2.241388 / 51.95% |
| RR | 2.957583 | 7568 | 46.19% | 3.412209 / 40.65% | 3.596086 / 42.11% | 2.581234 / 50.10% | 2.240804 / 51.90% |
| PF | 2.961293 | 7576 | 46.24% | 3.418701 / 40.72% | 3.600179 / 42.16% | 2.583378 / 50.22% | 2.242913 / 51.86% |
| PR | 2.961051 | 7577 | 46.25% | 3.418596 / 40.82% | 3.599776 / 42.07% | 2.583436 / 50.24% | 2.242396 / 51.86% |
| L4 | 3.086473 | 7322 | 44.69% | 3.467211 / 40.01% | 3.864182 / 39.67% | 2.651682 / 49.32% | 2.362817 / 49.76% |
| S4 | 3.048973 | 7399 | 45.16% | 3.450427 / 40.31% | 3.808264 / 39.92% | 2.612157 / 50.02% | 2.325042 / 50.39% |
| F4 | 3.042677 | 7370 | 44.98% | 3.449653 / 40.01% | 3.794928 / 39.84% | 2.606394 / 49.98% | 2.319734 / 50.10% |
| R4 | 3.041942 | 7378 | 45.03% | 3.443012 / 40.14% | 3.796051 / 39.75% | 2.608837 / 49.95% | 2.319867 / 50.29% |

## Target coverage

Early-only targets occur solely before the crop. Recent targets occur in the crop prefix, unseen targets in neither prefix. These three groups partition the panel. Other subsets can overlap. Lists include native top candidates, so listed targets need not have appeared earlier.

| Subset | Targets | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 16384 | 4096 | 4096 | 4096 | 4096 |
| Early only | 970 | 322 | 306 | 208 | 134 |
| Recent | 14174 | 3374 | 3401 | 3569 | 3830 |
| Unseen | 1240 | 400 | 389 | 319 | 132 |
| Changed keys | 14227 | 3487 | 3327 | 3656 | 3757 |
| Changed postings | 14193 | 3479 | 3313 | 3649 | 3752 |
| F only | 48 | 13 | 11 | 12 | 12 |
| R only | 59 | 23 | 13 | 11 | 12 |
| Listed by F | 13340 | 3109 | 3063 | 3497 | 3671 |
| Listed by R | 13351 | 3119 | 3065 | 3496 | 3671 |

## Conditional diagnostics

Gain is mean control loss minus reader loss within the subset. Wins and regressions count changes in top-one correctness. Accuracy differences are in percentage points. An em dash marks an empty subset.

| Reader vs control | Subset | Targets | Gain | Hits | Control hits | Δ pp | Wins | Regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF vs FF | All | 16384 | 0.000014 | 7575 | 7579 | -0.024 | 72 | 76 |
| RF vs FF | Early only | 970 | 0.008720 | 135 | 135 | 0.000 | 1 | 1 |
| RF vs FF | Recent | 14174 | -0.000467 | 7364 | 7368 | -0.028 | 71 | 75 |
| RF vs FF | Unseen | 1240 | -0.001300 | 76 | 76 | 0.000 | 0 | 0 |
| RF vs FF | Changed keys | 14227 | 0.000016 | 6953 | 6957 | -0.028 | 72 | 76 |
| RF vs FF | Changed postings | 14193 | 0.000016 | 6947 | 6951 | -0.028 | 72 | 76 |
| RF vs FF | F only | 48 | -2.010765 | 0 | 0 | 0.000 | 0 | 0 |
| RF vs FF | R only | 59 | 1.862801 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | All | 16384 | 0.000080 | 7568 | 7582 | -0.085 | 63 | 77 |
| RR vs FR | Early only | 970 | 0.008646 | 135 | 135 | 0.000 | 1 | 1 |
| RR vs FR | Recent | 14174 | -0.000372 | 7357 | 7371 | -0.099 | 62 | 76 |
| RR vs FR | Unseen | 1240 | -0.001451 | 76 | 76 | 0.000 | 0 | 0 |
| RR vs FR | Changed keys | 14227 | 0.000092 | 6947 | 6961 | -0.098 | 63 | 77 |
| RR vs FR | Changed postings | 14193 | 0.000092 | 6941 | 6955 | -0.099 | 63 | 77 |
| RR vs FR | F only | 48 | -2.015615 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | R only | 59 | 1.864305 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | All | 16384 | 0.000318 | 7568 | 7579 | -0.067 | 72 | 83 |
| RR vs FF | Early only | 970 | 0.011149 | 135 | 135 | 0.000 | 1 | 1 |
| RR vs FF | Recent | 14174 | -0.000517 | 7357 | 7368 | -0.078 | 71 | 82 |
| RR vs FF | Unseen | 1240 | 0.001390 | 76 | 76 | 0.000 | 0 | 0 |
| RR vs FF | Changed keys | 14227 | 0.000337 | 6947 | 6957 | -0.070 | 70 | 80 |
| RR vs FF | Changed postings | 14193 | 0.000336 | 6941 | 6951 | -0.070 | 70 | 80 |
| RR vs FF | F only | 48 | -2.006362 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | R only | 59 | 1.869843 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | All | 16384 | 0.084359 | 7568 | 7378 | 1.160 | 440 | 250 |
| RR vs R4 | Early only | 970 | 0.430954 | 135 | 94 | 4.227 | 46 | 5 |
| RR vs R4 | Recent | 14174 | 0.075537 | 7357 | 7206 | 1.065 | 394 | 243 |
| RR vs R4 | Unseen | 1240 | -0.085937 | 76 | 78 | -0.161 | 0 | 2 |
| RR vs R4 | Changed keys | 14227 | 0.085510 | 6947 | 6769 | 1.251 | 403 | 225 |
| RR vs R4 | Changed postings | 14193 | 0.085061 | 6941 | 6764 | 1.247 | 402 | 225 |
| RR vs R4 | F only | 48 | -0.260053 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | R only | 59 | 0.558821 | 0 | 0 | 0.000 | 0 | 0 |

<details><summary>English diagnostics</summary>

| Reader vs control | Subset | Targets | Gain | Hits | Control hits | Δ pp | Wins | Regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF vs FF | All | 4096 | 0.005871 | 1664 | 1661 | 0.073 | 22 | 19 |
| RF vs FF | Early only | 322 | 0.020404 | 34 | 33 | 0.311 | 1 | 0 |
| RF vs FF | Recent | 3374 | 0.005514 | 1612 | 1610 | 0.059 | 21 | 19 |
| RF vs FF | Unseen | 400 | -0.002812 | 18 | 18 | 0.000 | 0 | 0 |
| RF vs FF | Changed keys | 3487 | 0.006897 | 1507 | 1504 | 0.086 | 22 | 19 |
| RF vs FF | Changed postings | 3479 | 0.006912 | 1506 | 1503 | 0.086 | 22 | 19 |
| RF vs FF | F only | 13 | -1.929383 | 0 | 0 | 0.000 | 0 | 0 |
| RF vs FF | R only | 23 | 2.189610 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | All | 4096 | 0.005891 | 1665 | 1665 | 0.000 | 21 | 21 |
| RR vs FR | Early only | 322 | 0.020390 | 34 | 33 | 0.311 | 1 | 0 |
| RR vs FR | Recent | 3374 | 0.005554 | 1613 | 1614 | -0.030 | 20 | 21 |
| RR vs FR | Unseen | 400 | -0.002935 | 18 | 18 | 0.000 | 0 | 0 |
| RR vs FR | Changed keys | 3487 | 0.006920 | 1507 | 1507 | 0.000 | 21 | 21 |
| RR vs FR | Changed postings | 3479 | 0.006936 | 1506 | 1506 | 0.000 | 21 | 21 |
| RR vs FR | F only | 13 | -1.934295 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | R only | 23 | 2.191580 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | All | 4096 | 0.006029 | 1665 | 1661 | 0.098 | 24 | 20 |
| RR vs FF | Early only | 322 | 0.022574 | 34 | 33 | 0.311 | 1 | 0 |
| RR vs FF | Recent | 3374 | 0.005213 | 1613 | 1610 | 0.089 | 23 | 20 |
| RR vs FF | Unseen | 400 | -0.000412 | 18 | 18 | 0.000 | 0 | 0 |
| RR vs FF | Changed keys | 3487 | 0.006993 | 1507 | 1504 | 0.086 | 23 | 20 |
| RR vs FF | Changed postings | 3479 | 0.007010 | 1506 | 1503 | 0.086 | 23 | 20 |
| RR vs FF | F only | 13 | -1.924698 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | R only | 23 | 2.196904 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | All | 4096 | 0.030803 | 1665 | 1644 | 0.513 | 81 | 60 |
| RR vs R4 | Early only | 322 | 0.276921 | 34 | 24 | 3.106 | 10 | 0 |
| RR vs R4 | Recent | 3374 | 0.021579 | 1613 | 1602 | 0.326 | 71 | 60 |
| RR vs R4 | Unseen | 400 | -0.089519 | 18 | 18 | 0.000 | 0 | 0 |
| RR vs R4 | Changed keys | 3487 | 0.033388 | 1507 | 1488 | 0.545 | 75 | 56 |
| RR vs R4 | Changed postings | 3479 | 0.032766 | 1506 | 1487 | 0.546 | 75 | 56 |
| RR vs R4 | F only | 13 | -0.379738 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | R only | 23 | 0.758067 | 0 | 0 | 0.000 | 0 | 0 |

</details>

<details><summary>Chinese diagnostics</summary>

| Reader vs control | Subset | Targets | Gain | Hits | Control hits | Δ pp | Wins | Regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF vs FF | All | 4096 | -0.000976 | 1732 | 1728 | 0.098 | 11 | 7 |
| RF vs FF | Early only | 306 | -0.002647 | 53 | 53 | 0.000 | 0 | 0 |
| RF vs FF | Recent | 3401 | -0.000921 | 1672 | 1668 | 0.118 | 11 | 7 |
| RF vs FF | Unseen | 389 | -0.000142 | 7 | 7 | 0.000 | 0 | 0 |
| RF vs FF | Changed keys | 3327 | -0.001201 | 1553 | 1549 | 0.120 | 11 | 7 |
| RF vs FF | Changed postings | 3313 | -0.001206 | 1550 | 1546 | 0.121 | 11 | 7 |
| RF vs FF | F only | 11 | -1.990930 | 0 | 0 | 0.000 | 0 | 0 |
| RF vs FF | R only | 13 | 1.670014 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | All | 4096 | -0.000951 | 1725 | 1725 | 0.000 | 9 | 9 |
| RR vs FR | Early only | 306 | -0.002621 | 53 | 53 | 0.000 | 0 | 0 |
| RR vs FR | Recent | 3401 | -0.000886 | 1665 | 1665 | 0.000 | 9 | 9 |
| RR vs FR | Unseen | 389 | -0.000205 | 7 | 7 | 0.000 | 0 | 0 |
| RR vs FR | Changed keys | 3327 | -0.001171 | 1548 | 1548 | 0.000 | 9 | 9 |
| RR vs FR | Changed postings | 3313 | -0.001176 | 1545 | 1545 | 0.000 | 9 | 9 |
| RR vs FR | F only | 11 | -1.998505 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | R only | 13 | 1.670455 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | All | 4096 | -0.000530 | 1725 | 1728 | -0.073 | 10 | 13 |
| RR vs FF | Early only | 306 | -0.000363 | 53 | 53 | 0.000 | 0 | 0 |
| RR vs FF | Recent | 3401 | -0.000785 | 1665 | 1668 | -0.088 | 10 | 13 |
| RR vs FF | Unseen | 389 | 0.001559 | 7 | 7 | 0.000 | 0 | 0 |
| RR vs FF | Changed keys | 3327 | -0.000702 | 1548 | 1549 | -0.030 | 10 | 11 |
| RR vs FF | Changed postings | 3313 | -0.000705 | 1545 | 1546 | -0.030 | 10 | 11 |
| RR vs FF | F only | 11 | -1.987659 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | R only | 13 | 1.673610 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | All | 4096 | 0.199965 | 1725 | 1628 | 2.368 | 154 | 57 |
| RR vs R4 | Early only | 306 | 0.883801 | 53 | 26 | 8.824 | 27 | 0 |
| RR vs R4 | Recent | 3401 | 0.168753 | 1665 | 1595 | 2.058 | 127 | 57 |
| RR vs R4 | Unseen | 389 | -0.065082 | 7 | 7 | 0.000 | 0 | 0 |
| RR vs R4 | Changed keys | 3327 | 0.215985 | 1548 | 1452 | 2.885 | 144 | 48 |
| RR vs R4 | Changed postings | 3313 | 0.214751 | 1545 | 1450 | 2.867 | 143 | 48 |
| RR vs R4 | F only | 11 | -0.080545 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | R only | 13 | 0.055139 | 0 | 0 | 0.000 | 0 | 0 |

</details>

<details><summary>math diagnostics</summary>

| Reader vs control | Subset | Targets | Gain | Hits | Control hits | Δ pp | Wins | Regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF vs FF | All | 4096 | -0.001046 | 2051 | 2059 | -0.195 | 13 | 21 |
| RF vs FF | Early only | 208 | 0.014411 | 31 | 32 | -0.481 | 0 | 1 |
| RF vs FF | Recent | 3569 | -0.001956 | 1980 | 1987 | -0.196 | 13 | 20 |
| RF vs FF | Unseen | 319 | -0.000938 | 40 | 40 | 0.000 | 0 | 0 |
| RF vs FF | Changed keys | 3656 | -0.001172 | 1902 | 1910 | -0.219 | 13 | 21 |
| RF vs FF | Changed postings | 3649 | -0.001174 | 1900 | 1908 | -0.219 | 13 | 21 |
| RF vs FF | F only | 12 | -1.654752 | 0 | 0 | 0.000 | 0 | 0 |
| RF vs FF | R only | 11 | 1.755916 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | All | 4096 | -0.000896 | 2052 | 2059 | -0.171 | 11 | 18 |
| RR vs FR | Early only | 208 | 0.014157 | 31 | 32 | -0.481 | 0 | 1 |
| RR vs FR | Recent | 3569 | -0.001750 | 1981 | 1987 | -0.168 | 11 | 17 |
| RR vs FR | Unseen | 319 | -0.001146 | 40 | 40 | 0.000 | 0 | 0 |
| RR vs FR | Changed keys | 3656 | -0.001003 | 1903 | 1910 | -0.191 | 11 | 18 |
| RR vs FR | Changed postings | 3649 | -0.001005 | 1901 | 1908 | -0.192 | 11 | 18 |
| RR vs FR | F only | 12 | -1.658198 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | R only | 11 | 1.757930 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | All | 4096 | -0.001017 | 2052 | 2059 | -0.171 | 13 | 20 |
| RR vs FF | Early only | 208 | 0.017419 | 31 | 32 | -0.481 | 0 | 1 |
| RR vs FF | Recent | 3569 | -0.002419 | 1981 | 1987 | -0.168 | 13 | 19 |
| RR vs FF | Unseen | 319 | 0.002656 | 40 | 40 | 0.000 | 0 | 0 |
| RR vs FF | Changed keys | 3656 | -0.001099 | 1903 | 1910 | -0.191 | 13 | 20 |
| RR vs FF | Changed postings | 3649 | -0.001103 | 1901 | 1908 | -0.192 | 13 | 20 |
| RR vs FF | F only | 12 | -1.650573 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | R only | 11 | 1.767027 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | All | 4096 | 0.027603 | 2052 | 2046 | 0.146 | 64 | 58 |
| RR vs R4 | Early only | 208 | 0.192760 | 31 | 26 | 2.404 | 5 | 0 |
| RR vs R4 | Recent | 3569 | 0.027324 | 1981 | 1979 | 0.056 | 59 | 57 |
| RR vs R4 | Unseen | 319 | -0.076960 | 40 | 41 | -0.313 | 0 | 1 |
| RR vs R4 | Changed keys | 3656 | 0.022932 | 1903 | 1901 | 0.055 | 55 | 53 |
| RR vs R4 | Changed postings | 3649 | 0.023068 | 1901 | 1899 | 0.055 | 55 | 53 |
| RR vs R4 | F only | 12 | -0.280871 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | R only | 11 | 0.652872 | 0 | 0 | 0.000 | 0 | 0 |

</details>

<details><summary>QA diagnostics</summary>

| Reader vs control | Subset | Targets | Gain | Hits | Control hits | Δ pp | Wins | Regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF vs FF | All | 4096 | -0.003793 | 2128 | 2131 | -0.073 | 26 | 29 |
| RF vs FF | Early only | 134 | -0.002232 | 17 | 17 | 0.000 | 0 | 0 |
| RF vs FF | Recent | 3830 | -0.003944 | 2100 | 2103 | -0.078 | 26 | 29 |
| RF vs FF | Unseen | 132 | -0.001006 | 11 | 11 | 0.000 | 0 | 0 |
| RF vs FF | Changed keys | 3757 | -0.004136 | 1991 | 1994 | -0.080 | 26 | 29 |
| RF vs FF | Changed postings | 3752 | -0.004141 | 1991 | 1994 | -0.080 | 26 | 29 |
| RF vs FF | F only | 12 | -2.473122 | 0 | 0 | 0.000 | 0 | 0 |
| RF vs FF | R only | 12 | 1.543245 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | All | 4096 | -0.003725 | 2126 | 2133 | -0.171 | 22 | 29 |
| RR vs FR | Early only | 134 | -0.002401 | 17 | 17 | 0.000 | 0 | 0 |
| RR vs FR | Recent | 3830 | -0.003853 | 2098 | 2105 | -0.183 | 22 | 29 |
| RR vs FR | Unseen | 132 | -0.001366 | 11 | 11 | 0.000 | 0 | 0 |
| RR vs FR | Changed keys | 3757 | -0.004061 | 1989 | 1996 | -0.186 | 22 | 29 |
| RR vs FR | Changed postings | 3752 | -0.004066 | 1989 | 1996 | -0.187 | 22 | 29 |
| RR vs FR | F only | 12 | -2.476813 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FR | R only | 12 | 1.544542 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | All | 4096 | -0.003209 | 2126 | 2131 | -0.122 | 25 | 30 |
| RR vs FF | Early only | 134 | 0.000253 | 17 | 17 | 0.000 | 0 | 0 |
| RR vs FF | Recent | 3830 | -0.003555 | 2098 | 2103 | -0.131 | 25 | 30 |
| RR vs FF | Unseen | 132 | 0.003296 | 11 | 11 | 0.000 | 0 | 0 |
| RR vs FF | Changed keys | 3757 | -0.003523 | 1989 | 1994 | -0.133 | 24 | 29 |
| RR vs FF | Changed postings | 3752 | -0.003532 | 1989 | 1994 | -0.133 | 24 | 29 |
| RR vs FF | F only | 12 | -2.467764 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs FF | R only | 12 | 1.549810 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | All | 4096 | 0.079063 | 2126 | 2060 | 1.611 | 141 | 75 |
| RR vs R4 | Early only | 134 | 0.136713 | 17 | 18 | -0.746 | 4 | 5 |
| RR vs R4 | Recent | 3830 | 0.085225 | 2098 | 2030 | 1.775 | 137 | 69 |
| RR vs R4 | Unseen | 132 | -0.158237 | 11 | 12 | -0.758 | 0 | 1 |
| RR vs R4 | Changed keys | 3757 | 0.079242 | 1989 | 1928 | 1.624 | 129 | 68 |
| RR vs R4 | Changed postings | 3752 | 0.079327 | 1989 | 1928 | 1.626 | 129 | 68 |
| RR vs R4 | F only | 12 | -0.274126 | 0 | 0 | 0.000 | 0 | 0 |
| RR vs R4 | R only | 12 | 0.636376 | 0 | 0 | 0.000 | 0 | 0 |

</details>
